"""Identify every manta photo in a folder with one command.

    python predict.py --images path/to/new_photos --out predictions

For each photo it writes one row to predictions/predictions.csv (the five closest rays, their
similarities and whether the top ray is a confident match) and, with --sheets, a picture
predictions/<photo>_top5.jpg: one row per candidate ray, with the query crop next to that ray's
most similar catalog photos, cropped to the manta.
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd
from PIL import Image, ImageDraw

from manta_reid.pipeline import Identifier, letterbox, load_catalog_boxes, open_catalog_photo, open_photo

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".webp")
TOP_K = 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--images", required=True, help="folder of photos to identify")
    p.add_argument("--out", default="predictions", help="output folder (default: predictions)")
    p.add_argument("--models", default="models", help="folder with the three model files (default: models)")
    p.add_argument("--catalog-images", default=os.path.join("data", "manta_full", "images"),
                   help="catalog photos, used only to draw the --sheets pictures")
    p.add_argument("--boxes", default=os.path.join("annotations", "catalog_boxes.csv"),
                   help="detector boxes of the catalog photos, used to crop them in the --sheets pictures")
    p.add_argument("--sheets", action="store_true", help="also save a picture of the top five for each photo")
    p.add_argument("--per-ray", type=int, default=4, help="catalog photos per ray in the --sheets pictures")
    p.add_argument("--no-detector", action="store_true", help="use whole photos instead of detector crops")
    return p.parse_args()


def contact_sheet(pred, gallery, catalog_dir: str, boxes: dict, title: str, per_ray: int = 4,
                  tile: int = 220) -> Image.Image:
    """One row per top-5 ray: the query crop, then that ray's most similar catalog photos (cropped to the manta)."""
    pad, label_h, head_h = 8, 34, 28
    W = pad + (per_ray + 1) * (tile + pad)
    H = head_h + TOP_K * (tile + label_h + pad)
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 8), title, fill="black")
    query = letterbox(pred.query, tile)
    for r, c in enumerate(pred.ranked[:TOP_K]):
        y = head_h + r * (tile + label_h + pad)
        photos = gallery.ray_photos(pred.embedding, c.ray_id)
        sheet.paste(query, (pad, y))
        draw.text((pad, y + tile + 3), f"#{r + 1} {c.name}", fill="black")
        draw.text((pad, y + tile + 17), f"score {c.score:.3f}, {len(photos)} photos", fill="black")
        for j, (file, score) in enumerate(photos[:per_ray], start=1):
            im = open_catalog_photo(catalog_dir, file, boxes)
            x = pad + j * (tile + pad)
            sheet.paste(letterbox(im, tile) if im is not None else Image.new("RGB", (tile, tile), "gray"), (x, y))
            draw.text((x, y + tile + 3), f"{score:.3f}", fill="black")
    return sheet


def main() -> None:
    args = parse_args()
    files = sorted(f for f in os.listdir(args.images) if f.lower().endswith(PHOTO_TYPES))
    if not files:
        raise SystemExit(f"No photos found in {args.images}")
    os.makedirs(args.out, exist_ok=True)

    ident = Identifier(args.models)
    boxes = load_catalog_boxes(args.boxes) if args.sheets else {}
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
            sheet = contact_sheet(pred, ident.gallery, args.catalog_images, boxes, f"{f}: {verdict}", args.per_ray)
            sheet.save(os.path.join(args.out, os.path.splitext(f)[0] + "_top5.jpg"), quality=90)

    out_csv = os.path.join(args.out, "predictions.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {len(rows)} predictions to {out_csv}")


if __name__ == "__main__":
    main()
