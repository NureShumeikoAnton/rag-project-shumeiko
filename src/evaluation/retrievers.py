import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "retrieval"))

from hybrid import Retriever  # noqa: E402

KS = (5, 10)
METHODS = ("dense", "bm25", "hybrid")


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/eval-set.jsonl")
    if not source.is_file():
        sys.exit(f"eval set not found: {source}")
    pairs = [json.loads(line) for line in source.open(encoding="utf-8")]
    retriever = Retriever()
    found = {
        method: [[hit["id"] for hit in retriever.retrieve(pair["query"], method, max(KS))] for pair in pairs]
        for method in METHODS
    }

    print(f"pairs {len(pairs)}")
    print(f"{'retriever':<10}" + "".join(f"{f'R@{k}':>7}" for k in KS))
    for method in METHODS:
        hits = [[pair["chunk_id"] in ids[:k] for ids, pair in zip(found[method], pairs)] for k in KS]
        print(f"{method:<10}" + "".join(f"{sum(h) / len(pairs):>7.0%}" for h in hits))

    print("rank of the relevant chunk:")
    print(f"  {'#':<3}{'chunk':<10}" + "".join(f"{method:>8}" for method in METHODS))
    for number, pair in enumerate(pairs, 1):
        ranks = [ids.index(pair["chunk_id"]) + 1 if pair["chunk_id"] in ids else f">{max(KS)}"
                 for ids in (found[method][number - 1] for method in METHODS)]
        print(f"  {number:<3}{pair['chunk_id']:<10}" + "".join(f"{rank:>8}" for rank in ranks))


if __name__ == "__main__":
    main()
