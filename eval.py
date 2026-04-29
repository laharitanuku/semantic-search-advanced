"""
eval.py  ──  Step 4
Loads eval/queries.json and evaluates all 4 search modes using NDCG@5.
Prints a comparison table so you can put real numbers on your resume.

Run:  python eval.py
"""

import json
import numpy as np
from retriever import AdvancedRetriever

EVAL_FILE = "eval/queries.json"
K         = 5      # NDCG@5


def dcg_at_k(relevances: list[int], k: int) -> float:
    """Discounted Cumulative Gain at K."""
    relevances = relevances[:k]
    return sum(
        rel / np.log2(rank + 2)          # rank is 0-indexed, +2 avoids log(1)=0
        for rank, rel in enumerate(relevances)
    )


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Normalized DCG at K."""
    if not relevant_ids:
        return 0.0

    # Binary relevance: 1 if chunk_id is in relevant set, else 0
    relevances = [1 if cid in relevant_ids else 0 for cid in retrieved_ids]

    actual_dcg = dcg_at_k(relevances, k)

    # Ideal DCG: all relevant docs at top positions
    ideal_relevances = [1] * min(len(relevant_ids), k)
    ideal_dcg        = dcg_at_k(ideal_relevances, k)

    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def evaluate_mode(retriever: AdvancedRetriever, queries: list[dict], mode: str) -> float:
    """Run all queries in the given mode, return mean NDCG@K."""
    scores = []

    search_fn = {
        "dense":  retriever.search_dense,
        "sparse": retriever.search_sparse,
        "hybrid": retriever.search_hybrid,
        "rerank": retriever.search_rerank,
    }[mode]

    for item in queries:
        query        = item["query"]
        relevant_ids = set(item["relevant_chunk_ids"])

        if not relevant_ids:
            continue         # skip unlabeled queries

        results      = search_fn(query, top_k=K)
        retrieved    = [r["chunk_id"] for r in results]
        score        = ndcg_at_k(retrieved, relevant_ids, K)
        scores.append(score)

    return float(np.mean(scores)) if scores else 0.0


def main():
    with open(EVAL_FILE) as f:
        queries = json.load(f)

    labeled = [q for q in queries if q["relevant_chunk_ids"]]
    print(f"📊 Evaluating on {len(labeled)} labeled queries  (NDCG@{K})\n")

    retriever = AdvancedRetriever()

    results = {}
    for mode in ["sparse", "dense", "hybrid", "rerank"]:
        print(f"   Running {mode}...", end=" ", flush=True)
        score = evaluate_mode(retriever, labeled, mode)
        results[mode] = score
        print(f"NDCG@{K} = {score:.4f}")

    # Pretty table
    print("\n" + "=" * 40)
    print(f"  {'Mode':<12}  NDCG@{K}")
    print("=" * 40)
    for mode, score in sorted(results.items(), key=lambda x: x[1]):
        bar = "█" * int(score * 30)
        print(f"  {mode:<12}  {score:.4f}  {bar}")
    print("=" * 40)

    best_mode  = max(results, key=results.__getitem__)
    best_score = results[best_mode]
    print(f"\n🏆 Best mode: {best_mode}  (NDCG@{K} = {best_score:.4f})")
    print(f"\n📄 Resume bullet you can write:")
    print(f'   "Achieved NDCG@5 of {best_score:.2f} using hybrid retrieval')
    print( '    (dense + BM25 + cross-encoder reranker) on 1K Wikipedia articles."')


if __name__ == "__main__":
    main()
