"""Download the ShadowTransfer high-res images and binary masks (CC-BY-4.0, about 617 MB).

Source: https://huggingface.co/datasets/shagunmittal/ShadowTransfer
Saves to data/raw/<city>/<split>/{images,masks}/.  Run: python src/download_data.py
Safe to re-run: files already on disk are skipped, and each file is written to a .part file
first and renamed only when complete.
"""
import json, os, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CITIES, RAW, SPLITS

REPO = "https://huggingface.co"
DATASET = "shagunmittal/ShadowTransfer"
REVISION = "5bef90e85709948cf4579fb3296b3b82e5a7a69b"   # tag v1.0, the version cited in the README
KINDS = ["images", "masks"]
THREADS = 4          # more threads trigger Hugging Face rate limiting (HTTP 429)
RETRIES = 8
TIMEOUT = 60         # seconds per request


def with_retry(fn):
    """Call fn(), retrying with exponential backoff on rate limits, server errors and network errors."""
    for attempt in range(RETRIES):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
        if attempt == RETRIES - 1:
            raise err
        time.sleep(min(2 ** attempt * 5, 300))


def list_dir(path):
    """All file paths in one dataset folder (follows the API's pagination)."""
    out, url = [], f"{REPO}/api/datasets/{DATASET}/tree/{REVISION}/{path}"
    while url:
        def get(u=url):
            with urllib.request.urlopen(u, timeout=TIMEOUT) as r:
                return json.load(r), r.headers.get("Link", "")
        items, link = with_retry(get)
        out += [f["path"] for f in items if f["type"] == "file"]
        url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return out


def fetch(path):
    """Download one file unless it already exists. Returns 1 if downloaded, else 0."""
    city, _, split, kind, name = path.split("/")[1:]
    dst = os.path.join(RAW, city, split, kind, name)
    if os.path.exists(dst):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    def get():
        with urllib.request.urlopen(f"{REPO}/datasets/{DATASET}/resolve/{REVISION}/{path}", timeout=TIMEOUT) as r, \
                open(dst + ".part", "wb") as f:
            f.write(r.read())
    with_retry(get)
    os.replace(dst + ".part", dst)
    return 1


if __name__ == "__main__":
    files = [f for c in CITIES for s in SPLITS for k in KINDS
             for f in list_dir(f"data_cities/{c}/highres/{s}/{k}")]
    print(len(files), "files in the dataset")
    with ThreadPoolExecutor(THREADS) as ex:
        n = sum(ex.map(fetch, files))
    print("downloaded", n, "new files into", RAW)
