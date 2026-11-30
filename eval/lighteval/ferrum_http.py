"""HTTP and housekeeping helpers for ferrum_model.py (no lighteval import, so they test alone)."""
import atexit
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request


def _private_cache_dir():
    """$FERRUM_CACHE_DIR (run.sh points it into its own scratch dir) or a fresh temp dir removed at exit."""
    d = os.environ.get("FERRUM_CACHE_DIR")
    if d:
        return d
    d = tempfile.mkdtemp(prefix="ferrum-lighteval-")
    atexit.register(shutil.rmtree, d, True)
    return d


def _batches(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def call(url, path, body=None):
    """GET (no body) or POST JSON to ferrum-serve at `url` + `path`; the decoded JSON reply."""
    data = None if body is None else json.dumps(body).encode()
    headers = {"content-type": "application/json"}
    token = os.environ.get("FERRUM_TOKEN")  # the server's --token / $FERRUM_TOKEN; sent only when set
    if token:
        headers["authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url + path, data=data, headers=headers, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        raise RuntimeError(f"ferrum-serve {url}{path} returned {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"cannot reach ferrum-serve at {url}{path}: {e.reason}") from e
