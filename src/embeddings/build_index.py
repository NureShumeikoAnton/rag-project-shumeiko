import json
import shutil
import sys
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CONFIG = json.loads(Path("config/index.json").read_text(encoding="utf-8"))
BATCH = 1000


def folder_size(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "data/chunks.jsonl")
    if not source.is_file():
        sys.exit(f"chunks file not found: {source}")
    chunks = [json.loads(line) for line in source.open(encoding="utf-8")]
    texts = [chunk["text"] for chunk in chunks]
    model = SentenceTransformer(CONFIG["model"])
    longest = max(len(model.tokenizer(text)["input_ids"]) for text in texts)

    started = time.perf_counter()
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True)
    encoded = time.perf_counter() - started

    shutil.rmtree(CONFIG["index_path"], ignore_errors=True)
    client = chromadb.PersistentClient(path=CONFIG["index_path"])
    collection = client.create_collection(
        CONFIG["collection"], configuration={"hnsw": CONFIG["hnsw"]}, embedding_function=None
    )
    for start in range(0, len(chunks), BATCH):
        part = chunks[start:start + BATCH]
        collection.add(
            ids=[chunk["id"] for chunk in part],
            embeddings=vectors[start:start + BATCH],
            documents=[chunk["text"] for chunk in part],
            metadatas=[
                {key: chunk[key] for key in ("doc_id", "chunk_no", "title", "link")} for chunk in part
            ],
        )

    print(f"model {CONFIG['model']}, max_seq_length {model.max_seq_length}, longest chunk {longest} tokens")
    print(f"vectors {collection.count()}, dimension {vectors.shape[1]}, encoded in {encoded:.1f} s")
    print(f"index {CONFIG['index_path']}: {folder_size(CONFIG['index_path']) / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
