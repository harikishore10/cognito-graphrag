"""Save the demo corpus through the API, the same way the extension does.

    python scripts/seed_demo.py                       # local API, scripts/demo_urls.txt
    python scripts/seed_demo.py --api https://api.example.com --urls my_urls.txt

The script fetches each page itself and posts the HTML; the API never fetches URLs.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx

USER_AGENT = (
    "CognitoDemoSeeder/0.1 (portfolio project; https://github.com/harikishore10/cognito-graphrag)"
)


def read_urls(path: Path) -> list[str]:
    lines = (line.split("#", 1)[0].strip() for line in path.read_text().splitlines())
    return [line for line in lines if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--urls", type=Path, default=Path(__file__).with_name("demo_urls.txt"))
    parser.add_argument("--timeout", type=float, default=300, help="seconds to wait for processing")
    args = parser.parse_args()

    urls = read_urls(args.urls)
    pending: dict[str, str] = {}
    skipped = 0
    with (
        httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=30) as web,
        httpx.Client(base_url=args.api, timeout=30) as api,
    ):
        for url in urls:
            try:
                page = web.get(url)
                page.raise_for_status()
                saved = api.post("/documents", json={"url": url, "html": page.text})
                saved.raise_for_status()
            except httpx.HTTPError as exc:
                print(f"  skip  {url}: {exc}", file=sys.stderr)
                skipped += 1
                continue
            pending[saved.json()["id"]] = url
            print(f"  saved {url}")
            time.sleep(0.5)  # be polite to the source site

        print(f"waiting for {len(pending)} documents to process...")
        deadline = time.monotonic() + args.timeout
        failed = 0
        while pending and time.monotonic() < deadline:
            for doc_id, url in list(pending.items()):
                doc = api.get(f"/documents/{doc_id}").json()
                if doc["status"] == "ready":
                    print(f"  ready {url} ({doc['chunk_count']} chunks)")
                elif doc["status"] == "failed":
                    print(f"  FAIL  {url}: {doc['error']}", file=sys.stderr)
                    failed += 1
                else:
                    continue
                del pending[doc_id]
            time.sleep(1)

    for url in pending.values():
        print(f"  TIMEOUT {url}", file=sys.stderr)
    return 1 if failed or pending or skipped else 0


if __name__ == "__main__":
    sys.exit(main())
