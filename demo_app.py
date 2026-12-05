"""Streamlit demo: upload a manta belly photo and see the five most likely catalog rays.

    streamlit run demo_app.py
    streamlit run demo_app.py -- --models models --catalog data/manta_full --samples demo_photos

All the identification logic lives in manta_reid/pipeline.py; this file is only the page.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import pandas as pd
import streamlit as st
from PIL import ImageDraw

from manta_reid.pipeline import Identifier, load_catalog_info, open_photo

TOP_K = 5
SPECIES = {"A": "Reef manta (Mobula alfredi)", "B": "Oceanic manta (Mobula birostris)"}
SEX = {"M": "Male", "F": "Female", "U": "Unknown"}
CATALOG_URL = "https://www.mantarays.info/"


def parse_args() -> argparse.Namespace:
    """Paths come after `--` on the streamlit command line; defaults match the README layout."""
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="models", help="folder with the three model files")
    p.add_argument("--catalog", default=os.path.join("data", "manta_full"),
                   help="folder with images/ and mantas_index.json from scripts/download_photos.py")
    p.add_argument("--samples", default="demo_photos", help="optional folder of example photos to pick from")
    return p.parse_known_args(sys.argv[1:])[0]  # ignore arguments Streamlit itself adds


@st.cache_resource
def get_identifier(models_dir: str) -> Identifier:
    return Identifier(models_dir)


@st.cache_resource
def get_catalog_info(path: str) -> dict:
    return load_catalog_info(path)


def draw_box(im, box):
    out = im.copy()
    W, H = out.size
    ImageDraw.Draw(out).rectangle((box[0] * W, box[1] * H, box[2] * W, box[3] * H),
                                  outline=(0, 220, 120), width=max(3, W // 200))
    return out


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
gal = ident.gallery

with st.sidebar:
    st.header("Settings")
    use_crop = st.checkbox("Crop the manta with the detector", value=ident.detector is not None,
                           disabled=ident.detector is None,
                           help="The model was trained on crops, so keep this on unless the box is wrong.")
    if ident.detector is None:
        st.warning("Detector not available (models/detector_best.pt or the ultralytics package is missing). "
                   "Using the whole photo.")
    st.divider()
    epoch = ident.checkpoint_info.get("epoch")
    st.caption(f"Model: ResNet-18 + SupCon, `{ident.model_name}`"
               + (f" (best epoch {epoch + 1})" if epoch is not None else ""))
    st.caption(f"Catalog: {len(gal):,} photos of {len(gal.ray_ids)} rays")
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
    src, label = uploaded, uploaded.name
elif sample != "(none)":
    src, label = os.path.join(args.samples, sample), sample
else:
    st.info("Upload a photo or pick an example to start.")
    st.stop()

try:
    photo = open_photo(src)
except Exception as e:
    st.error(f"Could not open that image: {e}")
    st.stop()

t0 = time.time()
pred = ident.identify(photo, use_detector=use_crop)
elapsed = time.time() - t0

c1, c2 = st.columns(2)
with c1:
    st.image(draw_box(pred.photo, pred.box) if pred.box else pred.photo, caption=label, width="stretch")
with c2:
    if pred.box:
        st.image(pred.query, caption=f"Crop sent to the model (detector confidence {pred.box[4]:.2f})",
                 width="stretch")
    elif use_crop and ident.detector is not None:
        st.warning("The detector found no manta in this photo, so the whole photo is used. Results may be weaker.")

best = pred.ranked[0]
if pred.confident:
    st.success(f"**Match: {best.name}** (similarity {best.score:.3f}). Check the spots below to confirm.")
else:
    st.warning("**No confident match.** This may be a ray that is not in the catalog, or the photo may be "
               "unclear. The five closest rays are below for a person to check.")
st.caption(f"Took {elapsed:.2f} s on {ident.device}.")

st.subheader("Five closest rays")
top = pred.ranked[:TOP_K]
for col, (i, c) in zip(st.columns(TOP_K), enumerate(top, start=1)):
    with col:
        path = os.path.join(image_dir, c.best_file)
        if os.path.isfile(path):
            st.image(path, width="stretch")
        else:
            st.caption("(catalog photo not downloaded)")
        st.markdown(f"**#{i} {c.name}**  \nsimilarity {c.score:.3f}")

rows = []
for i, c in enumerate(top, start=1):
    m = mantas.get(c.ray_id, {})
    rows.append({"Rank": i, "Name": c.name, "Similarity": round(c.score, 3),
                 "MPRF #": m.get("MPRFWebsiteNumber") or "—", "Sex": SEX.get(m.get("Sex") or "", "—"),
                 "Species": SPECIES.get(m.get("Species") or "", "—"), "Best-matching catalog photo": c.best_file})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

with st.expander("About a ray"):
    names = [r["Name"] for r in rows]
    pick = st.selectbox("Ray", names)
    m = mantas.get(top[names.index(pick)].ray_id, {})
    if m:
        st.markdown(f"**{pick}**, first recorded {m.get('DateAdded') or '—'}"
                    + (" · marked deceased in the catalog" if m.get("Deceased") == "1" else ""))
        if (m.get("Comments") or "").strip():
            st.write(m["Comments"].strip())
    st.markdown(f"Verify on the [Manta Pacific catalog]({CATALOG_URL}).")
