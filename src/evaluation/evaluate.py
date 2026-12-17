import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from rag import answer  # noqa: E402
from hybrid import Retriever  # noqa: E402

TYPES = ("simple", "complex", "negative")


def doc(chunk_id):
    return chunk_id.split("-")[0]


def share(values):
    return f"{sum(values)}/{len(values)} ({sum(values) / len(values):.0%})" if values else "-"


def main():
    parser = argparse.ArgumentParser(description="Run the RAG system on the gold set and print aggregate metrics.")
    parser.add_argument("gold", nargs="?", default="tests/gold-set.jsonl")
    parser.add_argument("--retriever", choices=("hybrid", "dense", "bm25"), default="hybrid")
    parser.add_argument("--out", metavar="FILE", help="write every answer to a JSONL file")
    args = parser.parse_args()
    if not Path(args.gold).is_file():
        sys.exit(f"gold set not found: {args.gold}")
    gold = [json.loads(line) for line in open(args.gold, encoding="utf-8")]
    retriever = Retriever()

    rows = []
    for item in gold:
        record = answer(retriever, item["query"], args.retriever, 5)
        found = [source["id"] for source in record["sources"]]
        cited = [source["id"] for source in record["citations"]]
        relevant = set(item["chunk_ids"])
        rows.append({
            **item,
            "status": record["status"],
            "attempts": len(record["attempts"]),
            "hit": bool(relevant & set(found)),
            "all_found": relevant <= set(found),
            "cited_relevant": bool({doc(c) for c in relevant} & {doc(c) for c in cited}),
            "found": found,
            "cited": cited,
            "output": record["answer"],
        })
        print(f"{item['id']:>2} {item['type']:<8} {record['status']:<9} found {'+' if rows[-1]['hit'] else '-'} "
              f"cited {','.join(cited) or '-'}", flush=True)

    positive = [row for row in rows if row["type"] != "negative"]
    answered = [row for row in positive if row["status"] == "answered"]
    print()
    print(f"retriever {args.retriever}, queries {len(rows)}")
    for kind in TYPES[:2]:
        part = [row for row in rows if row["type"] == kind]
        print(f"Recall@5 {kind:<8} {share([row['hit'] for row in part])}")
    print(f"all relevant chunks in top-5 (complex) {share([row['all_found'] for row in rows if row['type'] == 'complex'])}")
    print(f"contract met (valid citations or refusal)  {share([row['status'] != 'uncertain' for row in rows])}")
    print(f"contract met on the first attempt          {share([row['attempts'] == 1 for row in rows])}")
    print(f"correct refusals on negative queries        "
          f"{share([row['status'] == 'refused' for row in rows if row['type'] == 'negative'])}")
    print(f"refusals on positive queries                {share([row['status'] == 'refused' for row in positive])}")
    print(f"answers citing a relevant discussion        {share([row['cited_relevant'] for row in answered])}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
