import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from rag import answer  # noqa: E402
from hybrid import Retriever  # noqa: E402


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def doc(chunk_id):
    return chunk_id.split("-")[0]


def main():
    gold = {item["id"]: item for item in map(json.loads, open("tests/gold-set.jsonl", encoding="utf-8"))}
    pairs = [json.loads(line) for line in open("tests/paraphrases.jsonl", encoding="utf-8")]
    retriever = Retriever()

    rows = []
    for pair in pairs:
        item = gold[pair["id"]]
        relevant = set(item["chunk_ids"])
        original = answer(retriever, item["query"], "hybrid", 5)
        changed = answer(retriever, pair["paraphrase"], "hybrid", 5)
        found = [{s["id"] for s in record["sources"]} for record in (original, changed)]
        cited = [{s["id"] for s in record["citations"]} for record in (original, changed)]
        row = {
            "id": item["id"],
            "hit": [bool(relevant & ids) for ids in found],
            "found": jaccard(*found),
            "cited": jaccard(*cited),
            "cited_docs": jaccard(*({doc(c) for c in ids} for ids in cited)),
        }
        rows.append(row)
        print(f"{row['id']:>3}  hit {'+' if row['hit'][0] else '-'}/{'+' if row['hit'][1] else '-'}  "
              f"top-5 J {row['found']:.2f}  cited J {row['cited']:.2f}  cited docs J {row['cited_docs']:.2f}")

    n = len(rows)
    print(f"pairs {n}")
    print(f"MR1 Recall@5 original {sum(r['hit'][0] for r in rows) / n:.0%}, "
          f"paraphrased {sum(r['hit'][1] for r in rows) / n:.0%}, "
          f"same hit status {sum(r['hit'][0] == r['hit'][1] for r in rows) / n:.0%}")
    print(f"MR2 mean Jaccard of top-5 chunks       {sum(r['found'] for r in rows) / n:.2f}")
    print(f"MR3 mean Jaccard of cited chunks       {sum(r['cited'] for r in rows) / n:.2f}, "
          f"of cited discussions {sum(r['cited_docs'] for r in rows) / n:.2f}")


if __name__ == "__main__":
    main()
