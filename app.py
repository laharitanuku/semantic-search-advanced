"""
app.py  ──  Step 5
Gradio web app – works locally AND deploys to Hugging Face Spaces.

Local run:    python app.py
HF Spaces:    push this whole folder to a Space, it auto-runs app.py
"""

import gradio as gr
from retriever import AdvancedRetriever

# Load retriever once at startup (not on every query)
retriever = AdvancedRetriever()


def format_results(results: list[dict]) -> str:
    """Turn result dicts into readable markdown."""
    if not results:
        return "No results found."

    lines = []
    for i, r in enumerate(results, 1):
        score_key = "rerank_score" if "rerank_score" in r else "score"
        score     = r.get(score_key, 0)
        lines.append(f"### {i}. {r['title']}")
        lines.append(f"*Score: {score:.4f} | Method: {r['method']}*")
        lines.append("")
        # Show up to 400 characters of the chunk
        preview = r["chunk_text"][:400].replace("\n", " ")
        lines.append(f"> {preview}...")
        lines.append("")
        lines.append("---")

    return "\n".join(lines)


def search(query: str, mode: str, top_k: int) -> str:
    if not query.strip():
        return "⚠️ Please enter a search query."

    mode_map = {
        "🔵 Dense (FAISS)":         "dense",
        "🟠 Sparse (BM25)":         "sparse",
        "🟣 Hybrid (RRF Fusion)":   "hybrid",
        "🏆 Rerank (Best Quality)": "rerank",
    }
    method  = mode_map[mode]
    results = {
        "dense":  retriever.search_dense,
        "sparse": retriever.search_sparse,
        "hybrid": retriever.search_hybrid,
        "rerank": retriever.search_rerank,
    }[method](query, top_k=top_k)

    return format_results(results)


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="Advanced Semantic Search",
    theme=gr.themes.Soft(),
) as demo:

    gr.Markdown("""
    # 🔍 Advanced Semantic Search Engine
    **Wikipedia knowledge base** · Dense + Sparse + Hybrid + Reranking

    Built with `sentence-transformers`, `faiss-cpu`, `bm25s`, and a `cross-encoder` reranker.
    """)

    with gr.Row():
        with gr.Column(scale=3):
            query_box = gr.Textbox(
                label="Search Query",
                placeholder="e.g. How does photosynthesis work?",
                lines=2,
            )
        with gr.Column(scale=1):
            mode_dropdown = gr.Dropdown(
                choices=[
                    "🔵 Dense (FAISS)",
                    "🟠 Sparse (BM25)",
                    "🟣 Hybrid (RRF Fusion)",
                    "🏆 Rerank (Best Quality)",
                ],
                value="🏆 Rerank (Best Quality)",
                label="Search Mode",
            )
            top_k_slider = gr.Slider(1, 10, value=5, step=1, label="Top-K results")

    search_btn = gr.Button("🔎 Search", variant="primary")

    output_md = gr.Markdown(label="Results")

    # Example queries
    gr.Examples(
        examples=[
            ["What is the theory of relativity?", "🏆 Rerank (Best Quality)", 5],
            ["Roman Empire history",               "🟣 Hybrid (RRF Fusion)",   5],
            ["photosynthesis process plants",      "🔵 Dense (FAISS)",         5],
            ["Python programming language",        "🟠 Sparse (BM25)",         5],
        ],
        inputs=[query_box, mode_dropdown, top_k_slider],
    )

    search_btn.click(
        fn=search,
        inputs=[query_box, mode_dropdown, top_k_slider],
        outputs=output_md,
    )
    # Also trigger on Enter key
    query_box.submit(
        fn=search,
        inputs=[query_box, mode_dropdown, top_k_slider],
        outputs=output_md,
    )

    gr.Markdown("""
    ---
    **Architecture:** `chunker.py` → `indexer.py` → `retriever.py` → `app.py`
    **Evaluation:** NDCG@5 across 4 retrieval modes (see `eval.py`)
    """)


if __name__ == "__main__":
    demo.launch(share=False)   # set share=True for a public tunnel link
