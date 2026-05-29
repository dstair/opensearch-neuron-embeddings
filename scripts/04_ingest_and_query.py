#!/usr/bin/env python3
"""Ingest the IMDB workshop dataset into the `movies` index (which has the
qwen-embedding ingest pipeline as its default) and run a few sample neural
queries.

Required env vars:
    AWS_PROFILE              (e.g. <your-profile>)
    STACK_NAME               CloudFormation stack name
    AWS_REGION               default: us-east-1
    OPENSEARCH_HOST          host:port reachable from this script (e.g. localhost:9443)
    OPENSEARCH_PASS          OpenSearch admin password
    OS_MODEL_ID              model id from 03_wire_opensearch.py output

Optional:
    OPENSEARCH_USER          default: admin
    INDEX_NAME               default: movies
    DATA_URL                 default: AWS workshops IMDB file
    DATA_PATH                default: /tmp/imdb-data-for-indexing.txt
    BULK_CHUNK               default: 25 documents per _bulk POST
    DOC_LIMIT                optional cap on number of docs to ingest
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Iterable, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import banner, require_env  # noqa: E402

import requests  # noqa: E402
from requests.auth import HTTPBasicAuth  # noqa: E402

requests.packages.urllib3.disable_warnings()  # type: ignore[attr-defined]


INDEX_NAME = os.environ.get("INDEX_NAME", "movies")
DATA_URL = os.environ.get(
    "DATA_URL",
    "https://static.us-east-1.prod.workshops.aws/public/"
    "7e14b4fe-7cda-4101-82f4-c7ecfb50b81e/static/search/imdb-data-for-indexing.txt",
)
DATA_PATH = Path(os.environ.get("DATA_PATH", "/tmp/imdb-data-for-indexing.txt"))
BULK_CHUNK = int(os.environ.get("BULK_CHUNK", "25"))
DOC_LIMIT = int(os.environ["DOC_LIMIT"]) if os.environ.get("DOC_LIMIT") else None


def _http(method: str, base: str, path: str, body=None, content_type="application/json",
          auth=None, ok_codes=(200, 201)):
    url = f"{base}{path}"
    if isinstance(body, (dict, list)):
        data = json.dumps(body)
    else:
        data = body
    r = requests.request(
        method, url, data=data, auth=auth, verify=False, timeout=300,
        headers={"Content-Type": content_type},
    )
    if r.status_code not in ok_codes:
        sys.exit(f"{method} {path} -> {r.status_code}\n{r.text[:500]}")
    if not r.text:
        return {}
    try:
        return r.json()
    except json.JSONDecodeError:
        return {"_raw": r.text}


def _download_data() -> Path:
    if DATA_PATH.exists() and DATA_PATH.stat().st_size > 0:
        return DATA_PATH
    print(f"Downloading {DATA_URL} -> {DATA_PATH}", flush=True)
    r = requests.get(DATA_URL, timeout=120)
    r.raise_for_status()
    DATA_PATH.write_bytes(r.content)
    return DATA_PATH


def _parse_docs(path: Path) -> Iterable[dict]:
    """Parse the workshop file. It has the shape:
       POST /_bulk
       {"index": {"_index": "..."}}
       {"title": ..., "plot": ..., ...}
       {"index": {"_index": "..."}}
       {...}
    Yields document dicts (the data lines).
    """
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("POST "):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "index" in obj and isinstance(obj["index"], dict):
                continue  # action line
            yield obj


def _format_doc(raw: dict) -> dict:
    title = raw.get("title", "") or ""
    plot = raw.get("plot", "") or ""
    return {
        "title": title,
        "plot": plot,
        "title_plus_plot": f"{title}. {plot}".strip(". "),
        "year": raw.get("year"),
        "rating": raw.get("rating"),
        "genres": raw.get("genres", []),
        "directors": raw.get("directors", []),
        "actors": raw.get("actors", []),
    }


def _bulk_body(docs: List[dict]) -> str:
    lines = []
    for d in docs:
        lines.append(json.dumps({"index": {"_index": INDEX_NAME}}))
        lines.append(json.dumps(d))
    return "\n".join(lines) + "\n"


def main() -> None:
    base_host = require_env("OPENSEARCH_HOST")
    if "://" not in base_host:
        base_host = f"https://{base_host}"
    base = base_host.rstrip("/")
    user = os.environ.get("OPENSEARCH_USER", "admin")
    password = require_env("OPENSEARCH_PASS")
    model_id = require_env("OS_MODEL_ID")
    auth = HTTPBasicAuth(user, password)

    banner("Connectivity check")
    info = _http("GET", base, "/", auth=auth)
    print(f"  cluster: {info.get('cluster_name')} version: {info.get('version', {}).get('number')}")

    banner("Loading documents")
    path = _download_data()
    raws = list(_parse_docs(path))
    if DOC_LIMIT:
        raws = raws[:DOC_LIMIT]
    docs = [_format_doc(r) for r in raws]
    print(f"  {len(docs)} documents to ingest from {path}")

    banner("Ingesting")
    sent = 0
    for i in range(0, len(docs), BULK_CHUNK):
        chunk = docs[i : i + BULK_CHUNK]
        body = _bulk_body(chunk)
        resp = _http("POST", base, "/_bulk", body=body,
                     content_type="application/x-ndjson", auth=auth)
        if resp.get("errors"):
            # Print the first error item and bail.
            first_err = next(
                (it for it in resp.get("items", []) if list(it.values())[0].get("error")),
                None,
            )
            sys.exit(f"Bulk error in chunk starting at {i}: {first_err}")
        sent += len(chunk)
        print(f"  ingested {sent}/{len(docs)}")

    # Refresh and report a count
    _http("POST", base, f"/{INDEX_NAME}/_refresh", body={}, auth=auth)
    count = _http("GET", base, f"/{INDEX_NAME}/_count", auth=auth)
    print(f"  index count: {count.get('count')}")

    banner("Sample neural queries")
    queries = [
        "movies about young wizards and magic schools",
        "psychological thrillers with unreliable narrators",
        "feel-good animated films for kids",
        "noir detective stories set in a big city",
    ]
    for q in queries:
        body = {
            "size": 3,
            "_source": ["title", "year", "genres"],
            "query": {
                "neural": {
                    "embedding": {
                        "query_text": q,
                        "model_id": model_id,
                        "k": 3,
                    }
                }
            },
        }
        resp = _http("POST", base, f"/{INDEX_NAME}/_search", body=body, auth=auth)
        hits = resp.get("hits", {}).get("hits", [])
        print(f"\n? {q!r}")
        for h in hits:
            src = h.get("_source", {})
            print(f"   - {src.get('title'):<40s} ({src.get('year')})  score={h.get('_score'):.4f}  genres={src.get('genres')}")

    print()
    print("Done. Try your own queries with:")
    print(f"  curl -k -u admin:****** -H 'Content-Type: application/json' \\")
    print(f"    {base}/{INDEX_NAME}/_search -d '{{\"query\":{{\"neural\":{{\"embedding\":{{\"query_text\":\"...\", \"model_id\":\"{model_id}\", \"k\":3}}}}}}}}'")


if __name__ == "__main__":
    main()
