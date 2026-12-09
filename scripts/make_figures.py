"""Make the report's figures from the saved results, and re-check the test numbers.

    python scripts/make_figures.py [--out report/figures]

Needs results/ (saved by the notebook) for the charts. The re-checks of the test numbers need only models/
(scripts/download_weights.py); the example figures also need data/manta_full/images (see README).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # run from the repo root
from manta_reid.pipeline import Identifier, open_photo  # noqa: E402

METHODS = ["SIFT", "OpenCLIP", "ResNet-18 SupCon"]
COLORS = {"SIFT": "#9a9a9a", "OpenCLIP": "#6a8fc7", "ResNet-18 SupCon": "#d1495b"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})


def results_chart(results_dir: str, out: str) -> None:
    """Bar chart of the five test metrics with 95% bootstrap ranges (Fig. 2)."""
    r = pd.read_csv(os.path.join(results_dir, "results_crop_test.csv")).set_index("method").loc[METHODS]
    metrics = ["top-1", "top-5", "mAP@5", "false-match rate", "accepted & correct"]
    labels = ["Top-1", "Top-5", "mAP@5", "False\nmatch (↓)", "Accepted\n& correct"]
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    x, w = np.arange(len(metrics)), 0.26
    for k, m in enumerate(METHODS):
        v = r.loc[m, metrics].to_numpy(float)
        lo = v - r.loc[m, [f"{c} low" for c in metrics]].to_numpy(float)
        hi = r.loc[m, [f"{c} high" for c in metrics]].to_numpy(float) - v
        ax.bar(x + (k - 1) * w, v, w, yerr=[lo, hi], capsize=1.5, color=COLORS[m], label=m,
               error_kw={"elinewidth": 0.6, "capthick": 0.6})
    ax.set_xticks(x, labels, fontsize=6.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of test queries")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


def full_vs_crop_chart(results_dir: str, out: str) -> None:
    """Top-1 and top-5 on full photos vs detector crops (Fig. 3)."""
    full = pd.read_csv(os.path.join(results_dir, "results_full.csv")).set_index("method").loc[METHODS]
    cropd = pd.read_csv(os.path.join(results_dir, "results_crop_test.csv")).set_index("method").loc[METHODS]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.6), sharey=True)
    for ax, metric in zip(axes, ["top-1", "top-5"]):
        x = np.arange(len(METHODS))
        ax.bar(x - 0.18, full[metric], 0.36, color="#d9d9d9", edgecolor="#888888", linewidth=0.4,
               label="full photo")
        ax.bar(x + 0.18, cropd[metric], 0.36, color=[COLORS[m] for m in METHODS], label="detector crop (colored)")
        for i, m in enumerate(METHODS):
            ax.text(i + 0.18, cropd.loc[m, metric] + 0.02, f"{cropd.loc[m, metric]:.0%}", ha="center", fontsize=6)
        ax.set_xticks(x, ["SIFT", "CLIP", "ResNet"], fontsize=7)
        ax.set_title(metric.capitalize(), fontsize=8)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Fraction of test queries")
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


def restrict_gallery(ident: Identifier, keep_files: set[str]) -> None:
    """Keep only the evaluation gallery (that split's gallery photos + distractors), as in the notebook."""
    g = ident.gallery
    mask = np.isin(g.files, list(keep_files))
    g.emb, g.files, g.rays = g.emb[mask], g.files[mask], g.rays[mask]
    g._order = np.argsort(g.rays, kind="stable")
    s = g.rays[g._order]
    g._starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    g._ends = np.r_[g._starts[1:], len(s)]
    g.ray_ids = s[g._starts]


def recheck_test(ident: Identifier, split: pd.DataFrame) -> None:
    """Recompute test top-1/top-5 from the exported embeddings; should match results_crop_test.csv."""
    q = split[(split["split"] == "test") & (split["role"] == "query")]
    keep = set(split.loc[((split["split"] == "test") & (split["role"] == "gallery"))
                         | (split["role"] == "distractor"), "file"])
    full_emb = dict(zip(ident.gallery.files, ident.gallery.emb))
    restrict_gallery(ident, keep)
    ranks = []
    for f, ray in zip(q["file"], q["manta_id"]):
        ranked = ident.gallery.rank(full_emb[f])
        ranks.append(next(i for i, c in enumerate(ranked, 1) if c.ray_id == ray))
    ranks = np.array(ranks)
    print(f"Re-check on {len(ranks)} test queries from the exported embeddings: "
          f"top-1 {np.mean(ranks == 1):.1%}, top-5 {np.mean(ranks <= 5):.1%}, "
          f"mAP@5 {np.mean(np.where(ranks <= 5, 1 / ranks, 0)):.3f}")


def unseen_ray_check(gallery_path: str, split: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> None:
    """How often a ray that is not in the catalog still gets a confident (wrong) name.

    Each test query is compared with a catalog that has its own ray removed, so any name given is wrong.
    Done twice: against the evaluation gallery (test gallery + distractors, as in the notebook; the report's
    24.5%) and against the whole catalog the demo searches (the report's 44.0%). The 95% range resamples
    whole test rays, so photos of one ray stay together. Needs only the exported embeddings.
    """
    g = np.load(gallery_path, allow_pickle=True)
    emb, files, rays = g["embeddings"], g["files"].astype(str), g["manta_id"].astype(str)
    cutoff = float(g["threshold"])
    pos = {f: i for i, f in enumerate(files)}
    q_rows = split[(split["split"] == "test") & (split["role"] == "query")]
    q = np.array([pos[f] for f in q_rows["file"]])
    eval_files = split.loc[((split["split"] == "test") & (split["role"] == "gallery"))
                           | (split["role"] == "distractor"), "file"]
    for name, cat in [("evaluation gallery", np.array([pos[f] for f in eval_files if f in pos])),
                      ("whole catalog", np.arange(len(files)))]:
        sim = emb[q] @ emb[cat].T
        sim[rays[q][:, None] == rays[cat][None, :]] = -1.0  # hide each query's own ray
        wrong = (sim.max(axis=1) >= cutoff).astype(float)
        test_rays = np.unique(rays[q])
        rng = np.random.default_rng(seed)
        boot = [np.concatenate([wrong[rays[q] == r] for r in rng.choice(test_rays, len(test_rays))]).mean()
                for _ in range(n_boot)]
        print(f"Ray not in the catalog, vs {name} ({len(cat):,} photos, {len(np.unique(rays[cat]))} rays): "
              f"confident wrong name for {wrong.mean():.1%} of {len(q)} test queries "
              f"(95% range {np.percentile(boot, 2.5):.1%}-{np.percentile(boot, 97.5):.1%})")


def tile(im: Image.Image, size: int = 300) -> Image.Image:
    """Letterbox a photo into a square tile so every panel has the same size."""
    im = im.copy()
    im.thumbnail((size, size))
    out = Image.new("RGB", (size, size), "white")
    out.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return out


def example_figure(ident: Identifier, rows: list[tuple[str, str, str | None]], image_dir: str, out: str) -> None:
    """Each row: query crop, then the best catalog photo of each top-5 ray (correct ray outlined in green)."""
    fig, axes = plt.subplots(len(rows), 6, figsize=(7.16, 1.45 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (path, title, true_ray) in enumerate(rows):
        pred = ident.identify(open_photo(path))
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        verdict = "match" if pred.confident else "no confident match"
        axes[r, 0].imshow(tile(pred.query))
        axes[r, 0].set_title(f"{title}\n[{verdict}]", fontsize=6.5)
        for j, c in enumerate(pred.ranked[:5], start=1):
            ax = axes[r, j]
            ax.imshow(tile(Image.open(os.path.join(image_dir, c.best_file)).convert("RGB")))
            ok = true_ray is not None and c.ray_id == true_ray
            ax.set_title(f"#{j} {c.name} ({c.score:.2f})", fontsize=6, color="#1a7f37" if ok else "black",
                         fontweight="bold" if ok else "normal")
            if ok:  # outline the correct ray
                for sp in ax.spines.values():
                    sp.set_visible(True); sp.set_color("#1a7f37"); sp.set_linewidth(2.5)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.2)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default="results")
    p.add_argument("--split", default=os.path.join("annotations", "split.csv"))
    p.add_argument("--models", default="models")
    p.add_argument("--images", default=os.path.join("data", "manta_full", "images"))
    p.add_argument("--demo-photos", default="demo_photos")
    p.add_argument("--out", default=os.path.join("report", "figures"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results_chart(args.results, os.path.join(args.out, "results_test.pdf"))
    full_vs_crop_chart(args.results, os.path.join(args.out, "full_vs_crop.pdf"))
    print("Saved charts to", args.out)

    split = pd.read_csv(args.split, dtype=str)
    gallery_path = os.path.join(args.models, "gallery_resnet_crop.npz")
    if not os.path.isfile(gallery_path):
        print("models/ missing (run scripts/download_weights.py): skipping the re-checks and example figures")
        return
    # These checks use only the exported embeddings, so they run without the catalog photos
    recheck_test(Identifier(args.models), split)
    unseen_ray_check(gallery_path, split)
    if not os.path.isdir(args.images):
        print("catalog images missing (run scripts/download_photos.py): skipping the example figures")
        return

    # Field photos the model never saw (taken by the author on a Kona night dive); no ground truth
    ident = Identifier(args.models)
    # Only the uncropped dive photos (kona_dive_N.jpg); the folder also holds cropped copies for the demo
    dive = sorted(f for f in os.listdir(args.demo_photos) if re.fullmatch(r"kona_dive_\d+\.jpg", f)) \
        if os.path.isdir(args.demo_photos) else []
    if dive:
        example_figure(ident, [(os.path.join(args.demo_photos, f), f"Dive photo {i}", None)
                               for i, f in enumerate(dive, 1)], args.images, os.path.join(args.out, "dive_examples.png"))

    # Test queries, ranked against the test gallery only (as in the evaluation); fixed picks so the figure is stable
    restrict_gallery(ident, set(split.loc[((split["split"] == "test") & (split["role"] == "gallery"))
                                          | (split["role"] == "distractor"), "file"]))
    q = split[(split["split"] == "test") & (split["role"] == "query")].reset_index(drop=True)
    picks = q.sample(3, random_state=7)
    rows = [(os.path.join(args.images, f), f"Query: {n}", ray)
            for f, n, ray in zip(picks["file"], picks["manta_name"], picks["manta_id"])]
    example_figure(ident, rows, args.images, os.path.join(args.out, "test_examples.png"))
    print("Saved example figures")


if __name__ == "__main__":
    main()
