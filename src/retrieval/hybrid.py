import json
import sys
from pathlib import Path

from bm25 import BM25Index
from search import load, search

CONFIG = json.loads(Path("config/rag.json").read_text(encoding="utf-8"))


def rrf(rankings, k=CONFIG["rrf_k"]):
    fused = {}
    for name, hits in rankings.items():
        for rank, hit in enumerate(hits, 1):
            entry = fused.setdefault(hit["id"], {**hit, "score": 0.0, "ranks": {}})
            entry["score"] += 1 / (k + rank)
            entry["ranks"][name] = rank
    return sorted(fused.values(), key=lambda hit: -hit["score"])


class Retriever:
    def __init__(self):
        self.model, self.collection = load()
        self.bm25 = BM25Index()

    def dense(self, query, k=CONFIG["top_k"]):
        return search(self.model, self.collection, query, k)

    def sparse(self, query, k=CONFIG["top_k"]):
        return self.bm25.search(query, k)

    def hybrid(self, query, k=CONFIG["top_k"]):
        candidates = CONFIG["candidates"]
        rankings = {"dense": self.dense(query, candidates), "bm25": self.sparse(query, candidates)}
        return rrf(rankings)[:k]

    def retrieve(self, query, method="hybrid", k=CONFIG["top_k"]):
        return {"dense": self.dense, "bm25": self.sparse, "hybrid": self.hybrid}[method](query, k)


def main():
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        sys.exit('usage: python src/retrieval/hybrid.py "query"')
    retriever = Retriever()
    print(f"query: {query}")
    for method in ("dense", "bm25", "hybrid"):
        print(f"{method}:")
        for rank, hit in enumerate(retriever.retrieve(query, method), 1):
            ranks = " ".join(f"{name} {place}" for name, place in hit.get("ranks", {}).items())
            print(f"  {rank}. {hit['id']:<10} {hit['score']:7.3f}  {hit['title'][:60]:<60} {ranks}")


if __name__ == "__main__":
    main()
