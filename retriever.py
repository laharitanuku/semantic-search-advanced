"""
retriever.py  ──  Step 3
AdvancedRetriever class with 4 search modes:
  1. dense   – FAISS cosine similarity only
  2. sparse  – BM25 keyword only
  3. hybrid  – RRF fusion of dense + sparse (top 30 candidates)
  4. rerank  – hybrid → cross-encoder reranker → final top-k  ← BEST MODE
"""

import pandas as pd
import numpy as np
import faiss
import bm25s
import pickle
from sentence_transformers import SentenceTransformer, CrossEncoder

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL   = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FAISS_INDEX    = "indices/faiss_index.faiss"
FAISS_META     = "indices/faiss_metadata.csv"
BM25_INDEX     = "indices/bm25_index.pkl"
CHUNKS_CSV     = "chunks/chunks.csv"
RRF_K          = 60          # RRF constant (standard value)
HYBRID_CANDS   = 30          # candidates passed to reranker
# ─────────────────────────────────────────────────────────────────────────────


def _rrf_score(rank: int, k: int = RRF_K) -> float:
    """Reciprocal Rank Fusion score for a result at given rank (1-indexed)."""
    return 1.0 / (k + rank)


class AdvancedRetriever:

    def __init__(self):
        print("🔄 Loading models and indices...")

        # Embedding model for dense search
        self.embed_model   = SentenceTransformer(EMBED_MODEL)

        # Cross-encoder for reranking
        self.cross_encoder = CrossEncoder(RERANK_MODEL)

        # FAISS
        self.faiss_index   = faiss.read_index(FAISS_INDEX)
        self.meta_df       = pd.read_csv(FAISS_META)

        # BM25
        with open(BM25_INDEX, "rb") as f:
            self.bm25 = pickle.load(f)

        # Full chunk texts (needed for reranking)
        self.chunks_df = pd.read_csv(CHUNKS_CSV)

        print("✅ Retriever ready!\n")

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _embed_query(self, query: str) -> np.ndarray:
        vec = self.embed_model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.astype(np.float32)

    def _faiss_search(self, query: str, top_k: int) -> list[dict]:
        """Return top_k results from FAISS dense index."""
        vec          = self._embed_query(query)
        scores, idxs = self.faiss_index.search(vec, top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], idxs[0])):
            if idx == -1:
                continue
            meta = self.meta_df.iloc[idx]
            results.append({
                "chunk_id":   meta["chunk_id"],
                "title":      meta["title"],
                "score":      float(score),
                "rank_dense": rank + 1,
            })
        return results

    def _bm25_search(self, query: str, top_k: int) -> list[dict]:
        """Return top_k results from BM25 sparse index."""
        tokenised = bm25s.tokenize([query], stopwords="en")
        results_raw, scores = self.bm25.retrieve(tokenised, k=top_k)

        results = []
        for rank, (chunk_idx, score) in enumerate(
            zip(results_raw[0], scores[0])
        ):
            row = self.chunks_df.iloc[int(chunk_idx)]
            results.append({
                "chunk_id":    row["chunk_id"],
                "title":       row["title"],
                "score":       float(score),
                "rank_sparse": rank + 1,
            })
        return results

    def _get_chunk_text(self, chunk_id: str) -> str:
        row = self.chunks_df[self.chunks_df["chunk_id"] == chunk_id]
        if row.empty:
            return ""
        return row.iloc[0]["chunk_text"]

    # ── Public search methods ─────────────────────────────────────────────────

    def search_dense(self, query: str, top_k: int = 5) -> list[dict]:
        """Mode 1 – dense only."""
        results = self._faiss_search(query, top_k)
        for r in results:
            r["chunk_text"] = self._get_chunk_text(r["chunk_id"])
            r["method"]     = "dense"
        return results

    def search_sparse(self, query: str, top_k: int = 5) -> list[dict]:
        """Mode 2 – BM25 sparse only."""
        results = self._bm25_search(query, top_k)
        for r in results:
            r["chunk_text"] = self._get_chunk_text(r["chunk_id"])
            r["method"]     = "sparse"
        return results

    def search_hybrid(self, query: str, top_k: int = 5) -> list[dict]:
        """Mode 3 – RRF fusion of dense + sparse."""
        dense_results  = self._faiss_search(query, top_k * 3)
        sparse_results = self._bm25_search(query, top_k * 3)

        # Accumulate RRF scores per chunk_id
        rrf_scores: dict[str, float] = {}

        for r in dense_results:
            cid = r["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + _rrf_score(r["rank_dense"])

        for r in sparse_results:
            cid = r["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + _rrf_score(r["rank_sparse"])

        # Sort by RRF score descending
        sorted_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)

        results = []
        for rank, cid in enumerate(sorted_ids[:top_k]):
            text = self._get_chunk_text(cid)
            meta = self.chunks_df[self.chunks_df["chunk_id"] == cid].iloc[0]
            results.append({
                "chunk_id":   cid,
                "title":      meta["title"],
                "chunk_text": text,
                "score":      rrf_scores[cid],
                "method":     "hybrid-rrf",
            })
        return results

    def search_rerank(self, query: str, top_k: int = 5) -> list[dict]:
        """Mode 4 – hybrid → cross-encoder reranker (BEST QUALITY)."""
        # Get more candidates for reranker to pick from
        candidates = self.search_hybrid(query, top_k=HYBRID_CANDS)

        # Score each candidate with cross-encoder
        pairs  = [[query, c["chunk_text"]] for c in candidates]
        scores = self.cross_encoder.predict(pairs)

        for cand, score in zip(candidates, scores):
            cand["rerank_score"] = float(score)

        # Re-sort by reranker score
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

        for c in candidates:
            c["method"] = "hybrid+rerank"

        return candidates[:top_k]
