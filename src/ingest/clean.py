import json
import re
import sys
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup

MIN_CHARS = 100
BLOCK_TAGS = ["p", "li", "br", "hr", "blockquote", "pre", "h1", "h2", "h3", "h4", "tr", "td", "th"]


def clean_text(fragment):
    soup = BeautifulSoup(fragment or "", "html.parser")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_after(" ")
    text = unicodedata.normalize("NFC", soup.get_text())
    return re.sub(r"\s+", " ", text).strip()


def build_document(question):
    answers = [a for a in question.get("answers", []) if a["score"] > 0]
    if not answers:
        return None
    answers.sort(key=lambda a: (not a["is_accepted"], -a["score"]))
    parts = [f"Question: {clean_text(question['body'])}"] + [f"Answer: {clean_text(a['body'])}" for a in answers]
    return {
        "doc_id": question["question_id"],
        "title": clean_text(question["title"]),
        "link": question["link"],
        "tags": question["tags"],
        "created": question["creation_date"],
        "text": " ".join(parts),
    }


def main():
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    questions = [json.loads(line) for line in raw.open(encoding="utf-8")]
    documents = [d for d in map(build_document, questions) if d]
    answered = len(documents)
    documents = [d for d in documents if len(d["text"]) >= MIN_CHARS]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for document in documents:
            f.write(json.dumps(document, ensure_ascii=False) + "\n")
    print(f"questions {len(questions)}, with positive answers {answered}, "
          f"at least {MIN_CHARS} characters {len(documents)}")


if __name__ == "__main__":
    main()
