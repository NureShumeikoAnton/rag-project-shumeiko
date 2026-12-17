import json
import re
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi

CONFIG = json.loads(Path("config/rag.json").read_text(encoding="utf-8"))
TOP_K = 5
STOPWORDS = set("""
a about after all also an and any are as at be been before being but by can could did do does doing
for from had has have having he her him his how i if in into is it its just me my no not of on or
other our out over she so some such than that the their them then there these they this those to
too under up very was we were what when where which while who why will with would you your
""".split())


def tokenize(text):
    return [token for token in re.findall(r"[a-z0-9]+", text.lower()) if token not in STOPWORDS]


class BM25Index:
    def __init__(self, path=CONFIG["chunks_path"]):
        if not Path(path).is_file():
            sys.exit(f"chunks file not found: {path}")
        self.chunks = [json.loads(line) for line in open(path, encoding="utf-8")]
        self.bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in self.chunks])

    def search(self, query, k=TOP_K):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [
            {
                "id": self.chunks[i]["id"],
                "score": float(scores[i]),
                "title": self.chunks[i]["title"],
                "link": self.chunks[i]["link"],
                "text": self.chunks[i]["text"],
            }
            for i in order
        ]


def main():
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        sys.exit('usage: python src/retrieval/bm25.py "query"')
    print(f"query: {query}")
    print(f"tokens: {' '.join(tokenize(query))}")
    for rank, hit in enumerate(BM25Index().search(query), 1):
        print(f"{rank}. {hit['id']:<10} {hit['score']:6.2f}  {hit['title']}")


if __name__ == "__main__":
    main()
