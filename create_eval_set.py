"""
create_eval_set.py  ──  Helper (run once)
Generates eval/queries.json  ─  a hand-labeled relevance set.

HOW IT WORKS:
  1. Runs a dense search for each seed query
  2. Shows you the top results in the terminal
  3. You TYPE which chunk_ids are actually relevant
  4. Saves the labeled set to eval/queries.json

Run:  python create_eval_set.py
"""

import json
import os
from retriever import AdvancedRetriever

os.makedirs("eval", exist_ok=True)

# ── Seed queries (edit these to match your Wikipedia topics) ──────────────────
SEED_QUERIES = [
    "What is machine learning?",
    "History of the Roman Empire",
    "How does photosynthesis work?",
    "Albert Einstein theory of relativity",
    "Climate change effects on oceans",
    "Python programming language history",
    "World War 2 causes and effects",
    "Human digestive system",
    "Solar system planets",
    "Football World Cup winners",
]
# ─────────────────────────────────────────────────────────────────────────────

TOP_K_SHOW = 8    # show this many results to judge


def main():
    retriever = AdvancedRetriever()
    labeled   = []

    output_file = "eval/queries.json"

    # Load existing progress so you can resume
    if os.path.exists(output_file):
        with open(output_file) as f:
            labeled = json.load(f)
        done_queries = {item["query"] for item in labeled}
        print(f"✅ Resuming – {len(labeled)} queries already labeled.\n")
    else:
        done_queries = set()

    for query in SEED_QUERIES:
        if query in done_queries:
            continue

        print("\n" + "=" * 60)
        print(f"QUERY: {query}")
        print("=" * 60)

        results = retriever.search_dense(query, top_k=TOP_K_SHOW)

        for i, r in enumerate(results):
            print(f"\n[{i+1}] chunk_id: {r['chunk_id']}")
            print(f"    title:    {r['title']}")
            print(f"    preview:  {r['chunk_text'][:200]}...")

        print("\n📝 Type the NUMBERS of relevant results (e.g. 1,3,5).")
        print("   Press ENTER to skip (no relevant results).")
        user_input = input("   Your choice: ").strip()

        relevant_ids = []
        if user_input:
            for token in user_input.split(","):
                token = token.strip()
                if token.isdigit():
                    idx = int(token) - 1
                    if 0 <= idx < len(results):
                        relevant_ids.append(results[idx]["chunk_id"])

        labeled.append({
            "query":              query,
            "relevant_chunk_ids": relevant_ids,
        })

        # Save after every query so you don't lose progress
        with open(output_file, "w") as f:
            json.dump(labeled, f, indent=2)

        print(f"   ✅ Saved. Labeled {len(labeled)}/{len(SEED_QUERIES)} queries.")

    print(f"\n🎉 All done! {len(labeled)} queries saved → {output_file}")


if __name__ == "__main__":
    main()
