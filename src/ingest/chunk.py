import json
import sys
from pathlib import Path

CHUNK_WORDS = 250
OVERLAP_WORDS = 40


def split_words(words):
    step = CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, max(len(words) - OVERLAP_WORDS, 1), step):
        yield words[start:start + CHUNK_WORDS]


def main():
    documents, out = Path(sys.argv[1]), Path(sys.argv[2])
    count = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for line in documents.open(encoding="utf-8"):
            document = json.loads(line)
            title = document["title"] if document["title"].endswith((".", "?", "!")) else document["title"] + "."
            for number, words in enumerate(split_words(document["text"].split())):
                chunk = {
                    "id": f"{document['doc_id']}-{number}",
                    "doc_id": document["doc_id"],
                    "chunk_no": number,
                    "title": document["title"],
                    "link": document["link"],
                    "text": f"{title} " + " ".join(words),
                }
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                count += 1
    print(f"chunks {count}")


if __name__ == "__main__":
    main()
