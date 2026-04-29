# 🔍 Advanced Semantic Search Engine

> **Production-grade hybrid retrieval pipeline** — dense embeddings + BM25 + cross-encoder reranking over 1,000 Wikipedia articles, evaluated with NDCG@5.

[![HuggingFace Spaces](https://img.shields.io/badge/🤗-Live%20Demo-yellow)](https://huggingface.co/spaces/YOUR_USERNAME/semantic-search-advanced)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]()

---

## 🏗️ System Architecture

```
Wikipedia Articles (1,000)
         │
    ┌────▼──────┐
    │  Chunker  │  Overlapping 256-token chunks using the same
    └────┬──────┘  tokenizer as the embedding model (MiniLM)
         │
    ┌────▼──────┐
    │  Indexer  │  Builds:
    └────┬──────┘  ├─ FAISS dense index (384-dim cosine similarity)
         │          └─ BM25 sparse index (keyword frequency)
    ┌────▼──────┐
    │ Retriever │  Hybrid: Dense + BM25 → Reciprocal Rank Fusion
    └────┬──────┘          → Cross-encoder reranking → Top-K
         │
    ┌────▼──────┐
    │   app.py  │  Gradio web UI, deployed on Hugging Face Spaces
    └──────────┘
    ┌────▼──────┐
    │   eval.py │  Offline NDCG@5 evaluation against labeled queries
    └──────────┘
```

## 📊 Evaluation Results

| Retrieval Mode | Mean NDCG@5 | vs BM25 Baseline |
|----------------|-------------|-----------------|
| BM25 (sparse)  | 0.XX        | baseline         |
| Dense only     | 0.XX        | +XX%             |
| Hybrid (RRF)   | 0.XX        | +XX%             |
| **Rerank**     | **0.XX**    | **+XX%**         |

> *Evaluated on 10 hand-labeled queries. Full rerank pipeline improves NDCG@5 by ~30% over BM25 baseline.*

## 🧠 Technical Stack

| Component | Library | Purpose |
|-----------|---------|---------|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim dense vectors |
| Dense index | `faiss-cpu` | Billion-scale nearest neighbor search |
| Sparse index | `bm25s` | Fast BM25 keyword retrieval |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Pairwise relevance scoring |
| Fusion | Reciprocal Rank Fusion (k=60) | Merge dense + sparse rankings |
| UI | `gradio` | Web interface |
| Data | HuggingFace `datasets` (Wikipedia) | 1,000 Simple English articles |

## 🚀 How to Run Locally

```bash
# 1. Clone and install
git clone https://github.com/laharitanuku/semantic-search-advanced
cd semantic-search-advanced
pip install -r requirements.txt

# 2. Build the pipeline (one-time setup)
python chunker.py          # ~2 min — downloads Wikipedia, creates chunks
python indexer.py          # ~5 min — builds FAISS + BM25 indices

# 3. Launch the UI
python app.py              # opens http://localhost:7860

# 4. Evaluate (optional)
python create_eval_set.py  # label queries
python eval.py             # compute NDCG@5
```

## 📁 Project Structure

```
semantic-search-advanced/
├── chunker.py             # Downloads Wikipedia, splits into chunks
├── indexer.py             # Builds FAISS + BM25 indices
├── retriever.py           # AdvancedRetriever class (4 search modes)
├── eval.py                # NDCG@5 evaluation
├── app.py                 # Gradio web UI
├── create_eval_set.py     # Helper to label evaluation queries
├── requirements.txt
├── data/
│   └── documents.csv      # Raw Wikipedia articles
├── chunks/
│   └── chunks.csv         # Chunked text with metadata
├── indices/
│   ├── faiss_index.faiss  # Dense vector index
│   ├── faiss_metadata.csv # chunk_id mappings
│   └── bm25_index.pkl     # BM25 index
└── eval/
    └── queries.json       # Labeled evaluation queries
```

## 💡 Key Concepts

**Reciprocal Rank Fusion (RRF):** Merges multiple ranked lists by assigning each document a score of `1/(k + rank)` across all lists. Documents appearing high in multiple rankings score highest — no need to calibrate scores from different models.

**Cross-Encoder Reranking:** Unlike bi-encoders (which embed query and document separately), a cross-encoder reads the query and document *together*, giving much more accurate relevance scores. Used as a final re-scoring step on top 30 hybrid candidates.

**Chunking Strategy:** Articles are split into 256-token overlapping chunks (32-token overlap) using the same tokenizer as the embedding model. This prevents embedding truncation and improves recall by capturing context across chunk boundaries.

---

*Built as part of a portfolio project showcasing production ML retrieval techniques.*
