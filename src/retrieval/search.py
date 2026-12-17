import json
import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CONFIG = json.loads(Path("config/index.json").read_text(encoding="utf-8"))
TOP_K = 5


def similarity(distance):
    return 1 - distance / 2 if CONFIG["hnsw"]["space"] == "l2" else 1 - distance


def load():
    if not Path(CONFIG["index_path"]).is_dir():
        sys.exit(f"index not found: {CONFIG['index_path']}, run src/embeddings/build_index.py first")
    try:
        model = SentenceTransformer(CONFIG["model"], local_files_only=True)
    except OSError:
        model = SentenceTransformer(CONFIG["model"])
    collection = chromadb.PersistentClient(path=CONFIG["index_path"]).get_collection(CONFIG["collection"])
    return model, collection


def search(model, collection, query, k=TOP_K):
    vector = model.encode([CONFIG["query_prefix"] + query], normalize_embeddings=True)
    result = collection.query(
        query_embeddings=vector, n_results=k, include=["documents", "metadatas", "distances"]
    )
    return [
        {
            "id": chunk_id,
            "score": similarity(distance),
            "title": metadata["title"],
            "link": metadata["link"],
            "text": text,
        }
        for chunk_id, distance, metadata, text in zip(
            result["ids"][0], result["distances"][0], result["metadatas"][0], result["documents"][0]
        )
    ]


def main():
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        sys.exit('usage: python src/retrieval/search.py "query"')
    model, collection = load()
    print(f"query: {query}")
    for rank, hit in enumerate(search(model, collection, query), 1):
        print(f"{rank}. {hit['id']:<10} {hit['score']:.3f}  {hit['title']}")


if __name__ == "__main__":
    main()
