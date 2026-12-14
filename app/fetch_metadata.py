import argparse
import email.utils
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.paths import METADATA_PATH, S2_CACHE_PATH, S2_DATES_PATH

API_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
FIELDS = "authors,citationCount,year,publicationDate,fieldsOfStudy,s2FieldsOfStudy,isOpenAccess,openAccessPdf,url"
BATCH_SIZE = 500  # API maximum for the batch endpoint
MIN_INTERVAL_S = 1.1  # the key allows 1 request per second
MAX_RETRIES = 5


def load_cache(path):
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    tmp.replace(path)


def fetch_dates(cache_path=S2_CACHE_PATH, dates_path=S2_DATES_PATH):
    """ISO times of the oldest and newest fetch in the cache, or None if there is no cache.

    "recorded" is False while the cache holds entries from before the dates were recorded: "oldest" is then
    the file's modification time, which is not necessarily when the data was fetched.
    """
    if not cache_path.exists():
        return None
    if dates_path.exists():
        with open(dates_path, encoding="utf-8") as f:
            return json.load(f)
    modified = datetime.fromtimestamp(cache_path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    return {"oldest": modified, "newest": modified, "recorded": False}


class Pacer:
    """Keeps every request, retries included, at least MIN_INTERVAL_S after the previous one started."""

    def __init__(self):
        self.last = 0.0

    def wait(self, extra=0.0):
        time.sleep(max(extra, MIN_INTERVAL_S - (time.monotonic() - self.last)))
        self.last = time.monotonic()


def retry_after_seconds(response, attempt):
    """Retry-After as seconds or as an HTTP date; exponential backoff if absent or unreadable."""
    value = response.headers.get("Retry-After")
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                when = email.utils.parsedate_to_datetime(value)
                return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError):
                pass
    return 2 ** attempt * 2


def fetch_batch(session, pacer, ids):
    """Return the API's list for these ids (None for papers it does not know)."""
    backoff = 0.0
    for attempt in range(MAX_RETRIES):
        pacer.wait(backoff)
        try:
            response = session.post(API_URL, params={"fields": FIELDS}, json={"ids": ids}, timeout=60)
        except requests.exceptions.RequestException as error:  # timeouts, dropped connections
            backoff = 2 ** attempt * 2
            print(f"  {type(error).__name__}, retrying in {backoff:.0f}s")
            continue
        if response.status_code == 200:
            try:
                return response.json()
            except ValueError:  # truncated or malformed body
                backoff = 2 ** attempt * 2
                print(f"  invalid JSON in the response, retrying in {backoff:.0f}s")
                continue
        if response.status_code in (429, 500, 502, 503, 504):
            backoff = retry_after_seconds(response, attempt)
            print(f"  HTTP {response.status_code}, retrying in {backoff:.0f}s")
            continue
        response.raise_for_status()
    raise RuntimeError(f"Giving up after {MAX_RETRIES} attempts")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only fetch this many papers (for testing)")
    parser.add_argument("--refresh", action="store_true",
                        help="Fetch every paper again (updates citation counts and open-access status)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("SEMANTIC_SCHOLAR_API")
    if not api_key:
        sys.exit("SEMANTIC_SCHOLAR_API is not set in .env")

    with open(METADATA_PATH, encoding="utf-8") as f:
        paper_ids = list(json.load(f))
    cache = load_cache(S2_CACHE_PATH)
    # Entries fetched with an older field list lack "fields_of_study": fetch them again.
    todo = [pid for pid in paper_ids if args.refresh or pid not in cache
            or (cache[pid] is not None and "fields_of_study" not in cache[pid])]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"{len(paper_ids)} papers, {len(cache)} cached, {len(todo)} to fetch")

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    previous = fetch_dates() if cache else None
    # Until every paper has been fetched again, the cache still holds entries from the earlier run.
    oldest = previous["oldest"] if previous else started
    recorded = previous["recorded"] if previous else True

    session = requests.Session()
    session.headers["x-api-key"] = api_key
    pacer = Pacer()
    for start in range(0, len(todo), BATCH_SIZE):
        ids = todo[start:start + BATCH_SIZE]
        results = fetch_batch(session, pacer, ids)
        for pid, item in zip(ids, results):
            if item is None:
                cache[pid] = None  # unknown to the API; do not ask again
            else:
                fields = list(item.get("fieldsOfStudy") or [])
                for f in item.get("s2FieldsOfStudy") or []:  # finer source; adds fields MAG lacked
                    if f.get("category") and f["category"] not in fields:
                        fields.append(f["category"])
                cache[pid] = {
                    "authors": [a.get("name") for a in item.get("authors") or [] if a.get("name")],
                    "citations": item.get("citationCount"),
                    "year": item.get("year"),
                    "publication_date": item.get("publicationDate"),
                    "fields_of_study": fields,
                    "is_open_access": item.get("isOpenAccess"),
                    "open_access_url": (item.get("openAccessPdf") or {}).get("url") or None,
                    "url": item.get("url"),
                }
        save_cache(cache, S2_CACHE_PATH)
        if start + BATCH_SIZE >= len(todo) and len(todo) == len(paper_ids):
            oldest, recorded = started, True
        save_cache({"oldest": oldest, "newest": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "recorded": recorded}, S2_DATES_PATH)
        print(f"  {min(start + BATCH_SIZE, len(todo))}/{len(todo)}")

    found = sum(v is not None for v in cache.values())
    print(f"Done: {found}/{len(cache)} papers found by the API. Saved to {S2_CACHE_PATH}")


if __name__ == "__main__":
    run()
