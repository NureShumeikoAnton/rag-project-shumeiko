import gzip
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.stackexchange.com/2.3"
SITE = "sports"
INCLUDE_TAGS = ["rules", "officiating", "scoring", "terminology"]
EXCLUDE_TAGS = {"trivia", "statistics", "history", "records"}
HEADERS = {"User-Agent": "rag-project-shumeiko", "Accept-Encoding": "gzip"}


def call(path, **params):
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            raw = error.read()
        data = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        if data.get("error_name") == "throttle_violation":
            time.sleep(30 * (attempt + 1))
            continue
        if "error_id" in data:
            raise RuntimeError(f"{data['error_name']}: {data.get('error_message')}")
        if data.get("backoff"):
            time.sleep(data["backoff"] + 1)
        return data
    raise RuntimeError("API throttling did not stop")


def make_filter():
    data = call("/filters/create", base="default", include="question.body;question.answers;answer.body", unsafe="false")
    return data["items"][0]["filter"]


def fetch_tag(tag, flt):
    since, page = 0, 1
    while True:
        data = call("/questions", site=SITE, tagged=tag, sort="creation", order="asc", fromdate=since,
                    pagesize=100, page=page, filter=flt)
        yield from data["items"]
        print(f"{tag}: page {page}, quota left {data.get('quota_remaining')}", flush=True)
        if not data.get("has_more"):
            return
        if page == 25:
            since, page = data["items"][-1]["creation_date"], 1
        else:
            page += 1
        time.sleep(1)


def main():
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    flt = make_filter()
    questions = {}
    for tag in INCLUDE_TAGS:
        for question in fetch_tag(tag, flt):
            if not EXCLUDE_TAGS & set(question["tags"]):
                questions[question["question_id"]] = question
    with out.open("w", encoding="utf-8") as f:
        for question_id in sorted(questions):
            f.write(json.dumps(questions[question_id], ensure_ascii=False) + "\n")
    print(f"saved {len(questions)} questions to {out}")


if __name__ == "__main__":
    main()
