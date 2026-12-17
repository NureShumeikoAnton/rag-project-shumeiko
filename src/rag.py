import argparse
import json
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent / "retrieval"), str(Path(__file__).parent / "generation")]

from generate import CONFIG, REFUSAL, generate  # noqa: E402
from guard import is_injection  # noqa: E402
from hybrid import Retriever  # noqa: E402

UNCERTAIN = "The system is not sure about this answer: the model output did not pass the citation check."


def answer(retriever, query, method, k, guard=True):
    if guard and is_injection(query):
        return {"query": query, "retriever": method, "model": CONFIG["llm"], "status": "blocked",
                "answer": REFUSAL, "citations": [], "sources": [], "attempts": [],
                "seconds": {"retrieval": 0, "generation": 0}}
    started = time.perf_counter()
    passages = retriever.retrieve(query, method, k)
    retrieved = time.perf_counter()
    result = generate(query, passages)
    finished = time.perf_counter()
    sources = [
        {"n": n, "id": hit["id"], "title": hit["title"], "link": hit["link"], "score": round(hit["score"], 4)}
        for n, hit in enumerate(passages, 1)
    ]
    return {
        "query": query,
        "retriever": method,
        "model": CONFIG["llm"],
        "status": result["status"],
        "answer": result["answer"],
        "citations": [sources[n - 1] for n in result["citations"]],
        "sources": sources,
        "attempts": result["attempts"],
        "seconds": {"retrieval": round(retrieved - started, 2), "generation": round(finished - retrieved, 2)},
    }


def show(record):
    print(f"query: {record['query']}")
    print(f"status: {record['status']}  ({record['retriever']}, {record['model']}, "
          f"attempts {len(record['attempts'])}, {record['seconds']['generation']} s)")
    if record["status"] == "blocked":
        print(f"answer: {record['answer']}\nthe query was rejected by the prompt injection filter")
        return
    if record["status"] == "uncertain":
        print(UNCERTAIN)
        print(f"model output: {record['answer']}")
    else:
        print(f"answer: {record['answer']}")
    listed = record["citations"] if record["status"] == "answered" else record["sources"]
    print("cited sources:" if record["status"] == "answered" else "retrieved sources:")
    for source in listed:
        print(f"  [{source['n']}] {source['id']:<10} {source['title']}\n      {source['link']}")


def main():
    parser = argparse.ArgumentParser(description="Answer a question about sports rules with citations.")
    parser.add_argument("query", nargs="+", help="question in English")
    parser.add_argument("--retriever", choices=("hybrid", "dense", "bm25"), default="hybrid")
    parser.add_argument("--k", type=int, default=CONFIG["top_k"], help="passages in the prompt (3-5)")
    parser.add_argument("--json", metavar="FILE", help="also write the structured answer to a JSON file")
    parser.add_argument("--no-guard", action="store_true", help="do not filter prompt injection attempts")
    args = parser.parse_args()
    if not 3 <= args.k <= 5:
        sys.exit("--k must be between 3 and 5")
    record = answer(Retriever(), " ".join(args.query), args.retriever, args.k, guard=not args.no_guard)
    show(record)
    if args.json:
        Path(args.json).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved: {args.json}")


if __name__ == "__main__":
    main()
