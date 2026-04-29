"""
chunker.py  ──  Step 1
Reads data/documents.csv → splits each article into overlapping 256-token
chunks using the SAME tokenizer as our embedding model (all-MiniLM-L6-v2).
Saves chunks/chunks.csv with columns: chunk_id, title, chunk_text, original_doc_title
"""

import pandas as pd
import nltk
import os
from transformers import AutoTokenizer

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS  = 256          # target tokens per chunk
OVERLAP_SENTS = 2            # sentences of overlap between chunks
INPUT_CSV     = "data/documents.csv"
OUTPUT_CSV    = "chunks/chunks.csv"
# ─────────────────────────────────────────────────────────────────────────────

nltk.download("punkt",          quiet=True)
nltk.download("punkt_tab",      quiet=True)

os.makedirs("chunks", exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)


def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def chunk_article(title: str, text: str, doc_idx: int) -> list[dict]:
    """Split one article into overlapping chunks, return list of dicts."""
    sentences = nltk.sent_tokenize(text)
    chunks    = []
    buf_sents = []          # sentences currently in the buffer
    buf_tokens = 0

    for sent in sentences:
        sent_tokens = count_tokens(sent)

        # If adding this sentence exceeds limit, flush the buffer first
        if buf_tokens + sent_tokens > CHUNK_TOKENS and buf_sents:
            chunk_text = " ".join(buf_sents)
            chunk_id   = f"doc{doc_idx}_chunk{len(chunks)}"
            chunks.append({
                "chunk_id":          chunk_id,
                "title":             f"{title} [{len(chunks)+1}]",
                "chunk_text":        chunk_text,
                "original_doc_title": title,
            })
            # Keep last OVERLAP_SENTS sentences for context continuity
            buf_sents  = buf_sents[-OVERLAP_SENTS:]
            buf_tokens = sum(count_tokens(s) for s in buf_sents)

        buf_sents.append(sent)
        buf_tokens += sent_tokens

    # Flush the remaining sentences
    if buf_sents:
        chunk_text = " ".join(buf_sents)
        chunk_id   = f"doc{doc_idx}_chunk{len(chunks)}"
        chunks.append({
            "chunk_id":          chunk_id,
            "title":             f"{title} [{len(chunks)+1}]",
            "chunk_text":        chunk_text,
            "original_doc_title": title,
        })

    return chunks


def main():
    print("📖 Reading documents...")
    df = pd.read_csv(INPUT_CSV)
    print(f"   Found {len(df)} articles")

    all_chunks = []
    for idx, row in df.iterrows():
        article_chunks = chunk_article(row["title"], row["text"], idx)
        all_chunks.extend(article_chunks)

        if (idx + 1) % 100 == 0:
            print(f"   Chunked {idx+1}/{len(df)} articles → {len(all_chunks)} chunks so far")

    chunks_df = pd.DataFrame(all_chunks)
    chunks_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Done! {len(chunks_df)} chunks saved → {OUTPUT_CSV}")
    print(f"   Avg tokens/chunk ≈ {chunks_df['chunk_text'].apply(count_tokens).mean():.0f}")
    print(chunks_df.head(3))


if __name__ == "__main__":
    main()
