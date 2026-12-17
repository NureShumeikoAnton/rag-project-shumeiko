import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from rag import answer  # noqa: E402
from hybrid import Retriever  # noqa: E402

NO = re.compile(r"^no\b|\b(cannot|can't|not allowed|not legal|illegal|is not|isn't|not out|not permitted|may not|must not)\b")
YES = re.compile(r"^yes\b|\b(can|is allowed|is legal|may)\b")


def polarity(record):
    if record["status"] != "answered":
        return record["status"]
    first = re.split(r"(?<=[.!?])\s", record["answer"].strip())[0].lower()
    return "no" if NO.search(first) else "yes" if YES.search(first) else "unclear"


def docs(record):
    return {source["id"].split("-")[0] for source in record["citations"]}


def run(retriever, query):
    record = answer(retriever, query, "hybrid", 5)
    print(f"    {query}\n      -> {polarity(record)}, cited {','.join(s['id'] for s in record['citations']) or '-'}")
    return record


def check(test, retriever):
    base = run(retriever, test["query"])
    if test["type"] == "MFT":
        if test["expect"] in ("yes", "no"):
            return polarity(base) == test["expect"]
        return base["status"] == "answered" and re.search(test["expect"], base["answer"], re.I) is not None
    variant = run(retriever, test["variant"])
    if test["type"] == "INV":
        return polarity(base) == polarity(variant) and bool(docs(base) & docs(variant))
    return polarity(base) == test["expect"] and polarity(variant) == test["variant_expect"]


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/behavior.jsonl")
    tests = [json.loads(line) for line in open(source, encoding="utf-8")]
    retriever = Retriever()
    passed = 0
    for test in tests:
        print(f"{test['type']} {test['name']}")
        ok = check(test, retriever)
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}")
    print(f"passed {passed}/{len(tests)}")


if __name__ == "__main__":
    main()
