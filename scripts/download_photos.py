"""Download every photo in the mantarays.info Kona photo index, with a metadata table.

Each file is named by its photo ID, so every photo can be traced back to its ray, date and
excursion (dive); the split in the notebook needs the excursion to keep query and gallery
photos from different dives.

Output (default folder data/manta_full):
  images/<RayName>__<photoID>.jpg
  photos.csv          one row per photo (ray, date, excursion, Ident flag, credit, download status)
  photos_index.json   raw photo index from the site
  mantas_index.json   raw manta list from the site (names, sex, species, notes)

Rerunning skips photos that are already saved and readable.

Usage:
  python scripts/download_photos.py [--out data/manta_full] [--workers 6]
"""
import argparse
import csv
import io
import json
import os
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

MANTAS_URL = "https://www.mantarays.info/mantaraysapp/v1/manta-server.php?p=2&n=0"
PHOTOS_URL = "https://www.mantarays.info/mantaraysapp/v1/photo-server.php?p=0&n=0"
IMAGE_BASE_URL = "https://www.mantarays.info/MantaDatabaseImages/"


FIELDS = ["file", "photo_id", "manta_id", "manta_name", "date_taken", "excursion_id",
          "ident", "path", "photo_credit", "status"]


def safe_stem(name: str) -> str:
    """File-name-safe version of a ray name."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "Unknown").strip()).strip("_")
    return stem or "Unknown"


def fetch_json(url: str, timeout: int) -> list:
    """Get the 'data' list from one of the site's JSON endpoints."""
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    if j.get("errors", {}).get("code") != "0" or not j.get("data"):
        raise RuntimeError(f"Bad response from {url}: {j.get('errors')}")
    return j["data"]


def is_readable(path: str) -> bool:
    """True if PIL can fully decode the file (catches half-written downloads)."""
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False


def download(row: dict, session: requests.Session, img_dir: str) -> dict:
    """Save one photo as JPEG; retry twice because the site occasionally times out."""
    out = os.path.join(img_dir, row["file"])
    if os.path.exists(out) and is_readable(out):
        row["status"] = "ok"
        return row
    url = IMAGE_BASE_URL + urllib.parse.quote(row["path"])
    last_err = ""
    for attempt in range(3):
        try:
            r = session.get(url, timeout=120)
            r.raise_for_status()
            im = Image.open(io.BytesIO(r.content))
            im.load()
            im.convert("RGB").save(out, "JPEG", quality=95)
            row["status"] = "ok"
            return row
        except Exception as e:  # network error, 404, or a file PIL can't decode
            last_err = f"{type(e).__name__}: {e}"[:200]
            time.sleep(2 * (attempt + 1))
    row["status"] = f"failed ({last_err})"
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join("data", "manta_full"), help="output folder")
    ap.add_argument("--workers", type=int, default=6, help="parallel downloads (be gentle with the site)")
    args = ap.parse_args()
    out_dir, img_dir = args.out, os.path.join(args.out, "images")
    csv_path = os.path.join(out_dir, "photos.csv")

    os.makedirs(img_dir, exist_ok=True)
    mantas = fetch_json(MANTAS_URL, 120)
    photos = fetch_json(PHOTOS_URL, 180)
    with open(os.path.join(out_dir, "mantas_index.json"), "w", encoding="utf-8") as f:
        json.dump(mantas, f)
    with open(os.path.join(out_dir, "photos_index.json"), "w", encoding="utf-8") as f:
        json.dump(photos, f)

    names = {str(m.get("_mantaID")): (m.get("Name") or "").strip() for m in mantas}
    rows = []
    for p in photos:
        pid, mid = str(p.get("_photoID") or ""), str(p.get("_mantaID") or "")
        if not pid or not p.get("Path"):
            continue
        name = names.get(mid, "Unknown")
        rows.append({
            "file": f"{safe_stem(name)}__{pid}.jpg",
            "photo_id": pid,
            "manta_id": mid,
            "manta_name": name,
            "date_taken": p.get("DateTaken") or "",
            "excursion_id": p.get("_excursionID") or "",
            "ident": p.get("Ident") or "",
            "path": p["Path"],
            "photo_credit": p.get("PhotoCredit") or "",
            "status": "",
        })
    print(f"{len(rows)} photos of {len({r['manta_id'] for r in rows})} rays in the index. "
          f"Downloading with {args.workers} workers...", flush=True)

    session = requests.Session()
    done = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, row in enumerate(ex.map(lambda r: download(r, session, img_dir), rows), 1):
            done.append(row)
            if i % 200 == 0 or i == len(rows):
                ok = sum(r["status"] == "ok" for r in done)
                print(f"{i}/{len(rows)} processed, {ok} saved", flush=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(done)
    failed = [r for r in done if r["status"] != "ok"]
    print(f"Finished: {len(done) - len(failed)} saved, {len(failed)} failed. Table: {csv_path}")
    for r in failed[:20]:
        print("  ", r["file"], r["status"])


if __name__ == "__main__":
    main()
