"""
indexer.py  ──  Step 2
Reads chunks/chunks.csv → builds two indices:
  1. FAISS dense index  (384-dim cosine similarity embeddings)
  2. BM25  sparse index (keyword overlap)
Saves everything to indices/
"""

import pandas as pd
import numpy as np
import faiss
import bm25s
import pickle
import os
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
CHUNKS_CSV     = "chunks/chunks.csv"
FAISS_INDEX    = "indices/faiss_index.faiss"
FAISS_META     = "indices/faiss_metadata.csv"
BM25_INDEX     = "indices/bm25_index.pkl"
BATCH_SIZE     = 64          # how many chunks to embed at once (lower if RAM issues)
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs("indices", exist_ok=True)


def build_faiss_index(chunks_df: pd.DataFrame):
    print("\n🔵 Building FAISS dense index...")
    model  = SentenceTransformer(EMBED_MODEL)
    texts  = chunks_df["chunk_text"].tolist()

    print(f"   Embedding {len(texts)} chunks in batches of {BATCH_SIZE}...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,   # cosine similarity via dot-product
        convert_to_numpy=True,
    )

    dim   = embeddings.shape[1]      # 384 for all-MiniLM-L6-v2
    index = faiss.IndexFlatIP(dim)   # Inner-Product = cosine (vectors are normalized)
    index.add(embeddings.astype(np.float32))

    faiss.write_index(index, FAISS_INDEX)
    print(f"   ✅ FAISS index saved  ({index.ntotal} vectors, {dim}-dim) → {FAISS_INDEX}")

    # Save metadata so we can map FAISS row-id → chunk info
    meta_df = chunks_df[["chunk_id", "title", "original_doc_title"]].copy()
    meta_df["faiss_id"] = range(len(meta_df))
    meta_df.to_csv(FAISS_META, index=False)
    print(f"   ✅ FAISS metadata saved → {FAISS_META}")


def build_bm25_index(chunks_df: pd.DataFrame):
    print("\n🟠 Building BM25 sparse index...")
    texts = chunks_df["chunk_text"].tolist()

    # Tokenise (simple whitespace split is fine for BM25)
    tokenised = bm25s.tokenize(texts, stopwords="en")

    retriever = bm25s.BM25()
    retriever.index(tokenised)

    with open(BM25_INDEX, "wb") as f:
        pickle.dump(retriever, f)

    print(f"   ✅ BM25 index saved → {BM25_INDEX}")


def main():
    print("📂 Loading chunks...")
    df = pd.read_csv(CHUNKS_CSV)
    print(f"   {len(df)} chunks loaded")

    build_faiss_index(df)
    build_bm25_index(df)

    print("\n🎉 All indices built successfully!")


if __name__ == "__main__":
    main()
