"""Identify every manta photo in a folder with one command.

    python predict.py --images path/to/new_photos --out predictions

For each photo it writes one row to predictions/predictions.csv (the five closest rays, their
similarities and whether the top ray is a confident match) and, with --sheets, a picture
predictions/<photo>_top5.jpg showing the crop next to the best catalog photo of each candidate.
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd
from PIL import Image, ImageDraw

from manta_reid.pipeline import Identifier, open_photo

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".webp")
TOP_K = 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--images", required=True, help="folder of photos to identify")
    p.add_argument("--out", default="predictions", help="output folder (default: predictions)")
    p.add_argument("--models", default="models", help="folder with the three model files (default: models)")
    p.add_argument("--catalog-images", default=os.path.join("data", "manta_full", "images"),
                   help="catalog photos, used only to draw the --sheets pictures")
    p.add_argument("--sheets", action="store_true", help="also save a picture of the top five for each photo")
    p.add_argument("--no-detector", action="store_true", help="use whole photos instead of detector crops")
    return p.parse_args()


def contact_sheet(pred, catalog_dir: str, title: str) -> Image.Image:
    """Crop on the left, then the best catalog photo of each of the top five rays."""
    h = 260
    tiles = [(pred.query, "query crop")]
    for i, c in enumerate(pred.ranked[:TOP_K], start=1):
        path = os.path.join(catalog_dir, c.best_file)
        im = Image.open(path).convert("RGB") if os.path.isfile(path) else Image.new("RGB", (h, h), "gray")
        tiles.append((im, f"#{i} {c.name}  {c.score:.3f}"))
    resized = [im.resize((max(1, round(im.width * h / im.height)), h)) for im, _ in tiles]
    W = sum(im.width for im in resized) + 10 * (len(resized) + 1)
    sheet = Image.new("RGB", (W, h + 60), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 5), title, fill="black")
    x = 10
    for im, (_, label) in zip(resized, tiles):
        sheet.paste(im, (x, 25))
        draw.text((x, h + 32), label, fill="black")
        x += im.width + 10
    return sheet


def main() -> None:
    args = parse_args()
    files = sorted(f for f in os.listdir(args.images) if f.lower().endswith(PHOTO_TYPES))
    if not files:
        raise SystemExit(f"No photos found in {args.images}")
    os.makedirs(args.out, exist_ok=True)

    ident = Identifier(args.models)
    if ident.detector is None and not args.no_detector:
        print("Warning: detector not available (models/detector_best.pt or ultralytics missing); using whole photos.")
    print(f"Model {ident.model_name}, {len(ident.gallery)} catalog photos of {len(ident.gallery.ray_ids)} rays, "
          f"device {ident.device}")

    rows = []
    for f in files:
        t = time.time()
        try:
            photo = open_photo(os.path.join(args.images, f))
        except Exception as e:  # unreadable file: report it and keep going
            print(f"{f}: could not open ({e})")
            continue
        pred = ident.identify(photo, use_detector=not args.no_detector)
        seconds = time.time() - t
        top = pred.ranked[:TOP_K]
        row = {"file": f, "verdict": "match" if pred.confident else "no confident match",
               "detector_conf": round(pred.box[4], 3) if pred.box else None, "seconds": round(seconds, 2)}
        for i, c in enumerate(top, start=1):
            row[f"top{i}_name"], row[f"top{i}_id"], row[f"top{i}_score"] = c.name, c.ray_id, round(c.score, 4)
        rows.append(row)
        verdict = f"MATCH {top[0].name}" if pred.confident else "no confident match"
        print(f"{f}: {verdict} | top 5: " + ", ".join(f"{c.name} ({c.score:.3f})" for c in top))
        if args.sheets:
            sheet = contact_sheet(pred, args.catalog_images, f"{f}: {verdict}")
            sheet.save(os.path.join(args.out, os.path.splitext(f)[0] + "_top5.jpg"), quality=90)

    out_csv = os.path.join(args.out, "predictions.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {len(rows)} predictions to {out_csv}")


if __name__ == "__main__":
    main()
