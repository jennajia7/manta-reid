"""Streamlit demo: upload a manta belly photo and see the five most likely catalog rays.

    streamlit run demo_app.py
    streamlit run demo_app.py -- --models models --catalog data/manta_full --samples demo_photos

For each of the five closest rays the page shows several of its catalog photos (most similar first),
cropped to the manta, and a side-by-side view to compare the query with any of them. All the
identification logic lives in manta_reid/pipeline.py; this file is only the page.
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import sys
import time

import pandas as pd
import streamlit as st
from PIL import ImageDraw

from manta_reid.pipeline import (Identifier, letterbox, load_catalog_boxes, load_catalog_info,
                                 open_catalog_photo, open_photo)

TOP_K = 5
TILE = 320          # pixel size of the square photo tiles
YOURS = (255, 170, 0)  # frame color that marks the user's own photo
SPECIES = {"A": "Reef manta (Mobula alfredi)", "B": "Oceanic manta (Mobula birostris)"}
SEX = {"M": "Male", "F": "Female", "U": "Unknown"}
CATALOG_URL = "https://www.mantarays.info/"


def parse_args() -> argparse.Namespace:
    """Paths come after `--` on the streamlit command line; defaults match the README layout."""
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="models", help="folder with the three model files")
    p.add_argument("--catalog", default=os.path.join("data", "manta_full"),
                   help="folder with images/, photos.csv and mantas_index.json from scripts/download_photos.py")
    p.add_argument("--boxes", default=os.path.join("annotations", "catalog_boxes.csv"),
                   help="detector boxes of the catalog photos, used to show them cropped")
    p.add_argument("--samples", default="demo_photos", help="optional folder of example photos to pick from")
    return p.parse_known_args(sys.argv[1:])[0]  # ignore arguments Streamlit itself adds


# ---- Cached loaders: each runs once per server, or once per distinct input ----
@st.cache_resource
def get_identifier(models_dir: str) -> Identifier:
    return Identifier(models_dir)


@st.cache_resource
def get_catalog_info(path: str) -> dict:
    return load_catalog_info(path)


@st.cache_resource
def get_boxes(path: str) -> dict:
    return load_catalog_boxes(path)


@st.cache_resource
def get_photo_info(path: str) -> dict:
    """file -> (date taken, photographer) from photos.csv, for the captions."""
    if not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["file"]: (r.get("date_taken") or "", r.get("photo_credit") or "") for r in csv.DictReader(f)}


@st.cache_resource(max_entries=16, show_spinner=False)
def identify(data: bytes, use_crop: bool, models_dir: str):
    """Identify a photo given as bytes; cached so moving a slider does not rerun the model.

    cache_resource keeps the result object as is. (cache_data would pickle it, which fails after Streamlit
    reloads manta_reid on a code change while the cached model still makes objects of the old classes.)
    """
    t0 = time.time()
    pred = get_identifier(models_dir).identify(open_photo(io.BytesIO(data)), use_detector=use_crop)
    return pred, time.time() - t0


@st.cache_data(max_entries=512, show_spinner=False)
def catalog_tile(image_dir: str, file: str, cropped: bool, size: int, boxes_path: str):
    """A catalog photo as a square tile (cropped to the manta if asked), or None if it is not downloaded."""
    im = open_catalog_photo(image_dir, file, get_boxes(boxes_path) if cropped else None)
    return None if im is None else letterbox(im, size)


def your_tile(im, size: int):
    """The user's photo as a tile with a thick colored frame, so it stands out from the catalog photos."""
    out = letterbox(im, size)
    ImageDraw.Draw(out).rectangle((0, 0, size - 1, size - 1), outline=YOURS, width=max(6, size // 32))
    return out


def draw_box(im, box):
    out = im.copy()
    W, H = out.size
    ImageDraw.Draw(out).rectangle((box[0] * W, box[1] * H, box[2] * W, box[3] * H),
                                  outline=(0, 220, 120), width=max(3, W // 200))
    return out


def photo_caption(file: str, score: float, long: bool = False) -> str:
    """Similarity and date; with long=True also the photographer, for the large comparison view."""
    date, credit = photo_info.get(file, ("", ""))
    parts = [f"{score:.3f}", date] + ([f"photo: {credit}"] if long and credit else [])
    return " · ".join(p for p in parts if p)


args = parse_args()
image_dir = os.path.join(args.catalog, "images")

st.set_page_config(page_title="Manta Ray ID", layout="wide")
st.title("Manta Ray Re-Identification")
st.write("Upload a photo of a manta's **belly**. The app crops the manta, compares its spot pattern with every "
         "photo in the Kona catalog, and lists the five most likely rays.")

try:
    with st.spinner("Loading models…"):
        ident = get_identifier(args.models)
except FileNotFoundError as e:
    st.error(f"{e}")
    st.stop()
mantas = get_catalog_info(os.path.join(args.catalog, "mantas_index.json"))
photo_info = get_photo_info(os.path.join(args.catalog, "photos.csv"))
have_boxes = bool(get_boxes(args.boxes))
gal = ident.gallery

with st.sidebar:
    st.header("Settings")
    use_crop = st.checkbox("Crop the manta with the detector", value=ident.detector is not None,
                           disabled=ident.detector is None,
                           help="The model was trained on crops, so keep this on unless the box is wrong.")
    if ident.detector is None:
        st.warning("Detector not available (models/detector_best.pt or the ultralytics package is missing). "
                   "Using the whole photo.")
    crop_catalog = st.checkbox("Show catalog photos cropped to the manta", value=have_boxes, disabled=not have_boxes,
                               help="Uses the detector boxes in annotations/catalog_boxes.csv. Turn off to see "
                                    "the full catalog photos.")
    per_ray = st.slider("Catalog photos per ray", 1, 8, 4,
                        help="How many of each candidate's photos to show, most similar first.")
    ray_names = sorted(((gal.names[r], r) for r in gal.ray_ids), key=lambda t: t[0].lower())
    hide = st.selectbox("Test: hide a ray from the catalog", ["(none)"] + [f"{n} (#{r})" for n, r in ray_names],
                        help="Leaves out every catalog photo of one ray, so a photo of that ray acts like a ray "
                             "the model has never seen. Shows what the app does with a new ray.")
    hidden_ray = None if hide == "(none)" else ray_names[[f"{n} (#{r})" for n, r in ray_names].index(hide)][1]
    st.divider()
    epoch = ident.checkpoint_info.get("epoch")
    st.caption(f"Model: ResNet-18 + SupCon, `{ident.model_name}`"
               + (f" (best epoch {epoch + 1})" if epoch is not None else ""))
    n_out = int((gal.rays == hidden_ray).sum()) if hidden_ray else 0
    st.caption(f"Catalog: {len(gal) - n_out:,} photos of {len(gal.ray_ids) - bool(hidden_ray)} rays"
               + (f" ({gal.names[hidden_ray]} hidden)" if hidden_ray else ""))
    if gal.threshold is not None:
        what = "gap between #1 and #2" if gal.rule == "margin" else "top score"
        st.caption(f"Confident when the {what} ≥ {gal.threshold:.3f} "
                   "(set on validation for about 10% false matches)")
    st.caption(f"Device: {ident.device}")

c_up, c_sample = st.columns([3, 2])
with c_up:
    uploaded = st.file_uploader("Belly photo", type=["jpg", "jpeg", "png"])
samples = sorted(f for f in glob.glob(os.path.join(args.samples, "*"))
                 if f.lower().endswith((".jpg", ".jpeg", ".png")))
with c_sample:
    sample = st.selectbox("…or pick an example photo", ["(none)"] + [os.path.basename(s) for s in samples])

if uploaded is not None:
    data, label = uploaded.getvalue(), uploaded.name
elif sample != "(none)":
    with open(os.path.join(args.samples, sample), "rb") as f:
        data, label = f.read(), sample
else:
    st.info("Upload a photo or pick an example to start.")
    st.stop()

try:
    pred, elapsed = identify(data, use_crop, args.models)
except Exception as e:
    st.error(f"Could not process that image: {e}")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    st.image(draw_box(pred.photo, pred.box) if pred.box else pred.photo, caption=label, width="stretch")
with c2:
    if pred.box:
        st.image(pred.query, caption=f"Crop sent to the model (detector confidence {pred.box[4]:.2f})",
                 width="stretch")
    elif use_crop and ident.detector is not None:
        st.warning("The detector found no manta in this photo, so the whole photo is used. Results may be weaker.")

# Test mode: drop the hidden ray from the ranking (the ranking already holds every ray, so this is exact)
ranked = [c for c in pred.ranked if c.ray_id != hidden_ray]
confident = gal.is_confident(ranked)
if hidden_ray is not None:
    n_hidden = int((gal.rays == hidden_ray).sum())
    st.info(f"**Test mode:** {gal.names[hidden_ray]} and all {n_hidden} of their catalog photos are hidden, so a "
            f"photo of {gal.names[hidden_ray]} acts like a ray that is not in the catalog. The right answer is "
            "then \"no confident match\".")

best = ranked[0]
if confident:
    st.success(f"**Match: {best.name}** (similarity {best.score:.3f}). Compare the spots below to confirm.")
else:
    st.warning("**No confident match.** This may be a ray that is not in the catalog, or the photo may be "
               "unclear. The five closest rays are below for a person to check.")
st.caption(f"Took {elapsed:.2f} s on {ident.device}.")

top = ranked[:TOP_K]
photos = {c.ray_id: gal.ray_photos(pred.embedding, c.ray_id) for c in top}


def show_tile(file: str, score: float, size: int = TILE) -> None:
    tile = catalog_tile(image_dir, file, crop_catalog, size, args.boxes)
    if tile is None:
        st.caption(f"({file} not downloaded; run scripts/download_photos.py)")
    else:
        st.image(tile, caption=photo_caption(file, score), width="stretch")


# ---- Overview: several photos of each candidate, most similar first ----
st.subheader("Five closest rays")
st.caption("Each row is one ray. Your photo comes first, in the orange frame; then the ray's catalog photos, "
           "sorted by similarity to yours (shown under each photo with the date it was taken). "
           "A ray's rank uses its best photo.")
for i, c in enumerate(top, start=1):
    ray_photos = photos[c.ray_id]
    # Title above the row, so your photo and the catalog photos start at the same height
    st.markdown(f"**#{i} {c.name}** · similarity {c.score:.3f} · {len(ray_photos)} catalog photo"
                + ("s" if len(ray_photos) != 1 else ""))
    cols = st.columns(1 + per_ray)
    with cols[0]:
        st.image(your_tile(pred.query, TILE), caption="▲ YOUR PHOTO", width="stretch")
    for col, (file, score) in zip(cols[1:], ray_photos[:per_ray]):
        with col:
            show_tile(file, score)
    st.divider()

# ---- Side-by-side comparison with any photo of one candidate ----
st.subheader("Compare side by side")
options = [f"#{i} {c.name}" for i, c in enumerate(top, start=1)]
pick = st.radio("Candidate", options, horizontal=True, label_visibility="collapsed")
cand = top[options.index(pick)]
ray_photos = photos[cand.ray_id]
n = len(ray_photos)

# Which of this ray's photos is shown (0 = most similar). Remembered per query photo and ray.
pos_key = f"pos_{hash(data)}_{cand.ray_id}"
st.session_state.setdefault(pos_key, 0)


def step(delta: int) -> None:
    st.session_state[pos_key] = min(max(st.session_state[pos_key] + delta, 0), n - 1)


k = st.session_state[pos_key]
file, score = ray_photos[k]
date, credit = photo_info.get(file, ("", ""))
prev_col, info_col, next_col = st.columns([1, 6, 1], vertical_alignment="center")
with prev_col:
    st.button("◀ Previous", on_click=step, args=(-1,), disabled=k == 0, width="stretch",
              key=f"prev_{pos_key}", help="A more similar photo of this ray")
with info_col:
    st.markdown(f"<div style='text-align:center'><b>{cand.name}: catalog photo {k + 1} of {n}</b> · similarity "
                f"{score:.3f}" + (f" · {date}" if date else "") + (f" · photo: {credit}" if credit else "")
                + "<br><span style='opacity:0.65'>sorted from most to least similar to your photo</span></div>",
                unsafe_allow_html=True)
with next_col:
    st.button("Next ▶", on_click=step, args=(1,), disabled=k >= n - 1, width="stretch",
              key=f"next_{pos_key}", help="A less similar photo of this ray")

left, right = st.columns(2)
with left:
    st.image(your_tile(pred.query, 720), caption="▲ YOUR PHOTO (what the model saw)", width="stretch")
with right:
    tile = catalog_tile(image_dir, file, crop_catalog, 720, args.boxes)
    if tile is None:
        st.caption(f"({file} not downloaded; run scripts/download_photos.py)")
    else:
        st.image(tile, caption=f"{cand.name}, catalog photo {k + 1} of {n}", width="stretch")
st.caption("Look at the dark marks between the gill slits and the spot clusters on the belly and wings; "
           "these stay the same for life.")

# ---- Catalog details ----
st.subheader("Catalog details")
rows = []
for i, c in enumerate(top, start=1):
    m = mantas.get(c.ray_id, {})
    rows.append({"Rank": i, "Name": c.name, "Similarity": round(c.score, 3),
                 "Photos": len(photos[c.ray_id]),
                 "MPRF #": m.get("MPRFWebsiteNumber") or "—", "Sex": SEX.get(m.get("Sex") or "", "—"),
                 "Species": SPECIES.get(m.get("Species") or "", "—"), "Best-matching catalog photo": c.best_file})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

with st.expander("About a ray"):
    names = [r["Name"] for r in rows]
    about = st.selectbox("Ray", names)
    m = mantas.get(top[names.index(about)].ray_id, {})
    if m:
        st.markdown(f"**{about}**, first recorded {m.get('DateAdded') or '—'}"
                    + (" · marked deceased in the catalog" if m.get("Deceased") == "1" else ""))
        if (m.get("Comments") or "").strip():
            st.write(m["Comments"].strip())
    st.markdown(f"Verify on the [Manta Pacific catalog]({CATALOG_URL}).")
