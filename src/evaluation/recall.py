import json
import sys
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

CONFIG = json.loads(Path("config/index.json").read_text(encoding="utf-8"))
KS = (5, 10)
BATCH = 1000
VARIANTS = [
    ("max_neighbors 4", {"max_neighbors": 4}),
    ("max_neighbors 64", {"max_neighbors": 64}),
    ("ef_construction 10", {"ef_construction": 10}),
    ("ef_search 10", {"ef_search": 10}),
    ("ef_search 500", {"ef_search": 500}),
]


def recall(found, expected, k):
    return sum(chunk_id in ids[:k] for ids, chunk_id in zip(found, expected)) / len(expected)


def exact(vectors, ids, queries):
    order = np.argsort(-(queries @ vectors.T), axis=1)[:, :max(KS)]
    return [[ids[i] for i in row] for row in order]


def hnsw(client, vectors, ids, queries, change):
    collection = client.create_collection(
        "variant", configuration={"hnsw": {**CONFIG["hnsw"], **change}}, embedding_function=None
    )
    for start in range(0, len(ids), BATCH):
        collection.add(ids=ids[start:start + BATCH], embeddings=vectors[start:start + BATCH])
    found = collection.query(query_embeddings=queries, n_results=max(KS), include=[])["ids"]
    client.delete_collection("variant")
    return found


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/eval-set.jsonl")
    if not source.is_file():
        sys.exit(f"eval set not found: {source}")
    if not Path(CONFIG["index_path"]).is_dir():
        sys.exit(f"index not found: {CONFIG['index_path']}, run src/embeddings/build_index.py first")
    pairs = [json.loads(line) for line in source.open(encoding="utf-8")]
    expected = [pair["chunk_id"] for pair in pairs]
    collection = chromadb.PersistentClient(path=CONFIG["index_path"]).get_collection(CONFIG["collection"])
    stored = collection.get(include=["embeddings"])
    ids, vectors = stored["ids"], np.array(stored["embeddings"])
    model = SentenceTransformer(CONFIG["model"])
    client = chromadb.EphemeralClient()

    queries = model.encode([CONFIG["query_prefix"] + pair["query"] for pair in pairs], normalize_embeddings=True)
    indexed = collection.query(query_embeddings=queries, n_results=max(KS), include=[])["ids"]
    runs = [("exact", exact(vectors, ids, queries)), (CONFIG["index_path"], indexed)]
    runs += [(name, hnsw(client, vectors, ids, queries, change)) for name, change in VARIANTS]

    print(f"pairs {len(pairs)}, vectors {len(ids)}")
    print(f"{'search':<20}" + "".join(f"{f'R@{k}':>7}" for k in KS))
    for name, found in runs:
        print(f"{name:<20}" + "".join(f"{recall(found, expected, k):>7.0%}" for k in KS))

    print(f"missed in top-{min(KS)} with {CONFIG['index_path']}:")
    for pair, found in zip(pairs, indexed):
        if pair["chunk_id"] in found[:min(KS)]:
            continue
        rank = found.index(pair["chunk_id"]) + 1 if pair["chunk_id"] in found else f">{max(KS)}"
        print(f"  {pair['chunk_id']:<10} rank {rank:<4} top-1 {found[0]:<10} {pair['query']}")


if __name__ == "__main__":
    main()
