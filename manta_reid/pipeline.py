"""Inference pipeline shared by the command-line tool (predict.py) and the demo app (demo_app.py).

One photo goes through four steps, each matching the training notebook exactly:
  1. shrink the photo so its long side is 1024 px (the notebook detects and crops on 1024-px copies);
  2. find the manta with the YOLOv8n detector and crop it with a 10% margin;
  3. turn the crop into a 128-number embedding with the fine-tuned ResNet-18;
  4. score every catalog ray by its best-matching photo (cosine similarity) and decide whether the
     top ray is a "confident match" using the cutoff that was tuned on the validation rays.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageOps
from torchvision import transforms as T

# These values must match MantaRayID.ipynb (Sections 3 and 7); changing them breaks the comparison
# with the gallery embeddings, which were computed in the notebook.
IMG_SIZE = 320       # ResNet input size used in training
EMB_DIM = 128        # embedding size
MAX_SIDE = 1024      # long side of the photo before detection
DET_CONF = 0.25      # detector confidence threshold (Ultralytics default)
CROP_MARGIN = 0.10   # extra margin around the box so wing tips are not cut off

EVAL_TF = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(),
                     T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])  # ImageNet statistics


def pick_device() -> str:
    """Use a GPU when there is one (CUDA or Apple Silicon), otherwise the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Embedder(nn.Module):
    """ResNet-18 backbone plus a two-layer projection head, with L2-normalised output.

    The same class is used in training; normalising makes the dot product of two embeddings their
    cosine similarity.
    """

    def __init__(self, dim: int = EMB_DIM):
        super().__init__()
        self.backbone = torchvision.models.resnet18(weights=None)  # weights come from the checkpoint
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone(x)), dim=1)


def load_embedder(path: str, device: str) -> tuple[Embedder, dict]:
    """Load the fine-tuned model and return it with the checkpoint's metadata (epoch, validation scores)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)  # our own file; it also stores Python floats
    model = Embedder()
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), {k: v for k, v in ck.items() if k not in ("model", "opt", "sched")}


def load_detector(path: str | None):
    """Load the YOLOv8n manta detector, or return None if the file or the ultralytics package is missing."""
    if not path or not os.path.isfile(path):
        return None
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    return YOLO(path)


def open_photo(path_or_file) -> Image.Image:
    """Open a photo as RGB, rotated upright using its EXIF tag (phone photos are often stored sideways)."""
    return ImageOps.exif_transpose(Image.open(path_or_file)).convert("RGB")


def shrink(im: Image.Image) -> Image.Image:
    """Copy of the photo with its long side at most MAX_SIDE pixels."""
    im = im.copy()
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    return im


def detect(detector, im: Image.Image):
    """Most confident manta box as (x1, y1, x2, y2, confidence) in 0-1 coordinates, or None."""
    r = detector.predict(im, conf=DET_CONF, verbose=False)[0]
    if not len(r.boxes):
        return None
    j = int(r.boxes.conf.argmax())
    return (*r.boxes.xyxyn[j].tolist(), float(r.boxes.conf[j]))


def crop(im: Image.Image, box) -> Image.Image:
    """Crop a box given in 0-1 coordinates, widened by CROP_MARGIN on every side."""
    x1, y1, x2, y2 = box[:4]
    mw, mh = (x2 - x1) * CROP_MARGIN, (y2 - y1) * CROP_MARGIN
    W, H = im.size
    return im.crop((max(0, (x1 - mw) * W), max(0, (y1 - mh) * H),
                    min(W, (x2 + mw) * W), min(H, (y2 + mh) * H)))


@torch.no_grad()
def embed(model: Embedder, im: Image.Image, device: str) -> np.ndarray:
    """128-number embedding of one (cropped) photo."""
    x = EVAL_TF(im.convert("RGB")).unsqueeze(0).to(device)
    return model(x).float().cpu().numpy()[0]


@dataclass
class Candidate:
    """One catalog ray in a ranked list."""
    ray_id: str
    name: str
    score: float      # cosine similarity of the ray's best-matching catalog photo
    best_file: str    # that photo's file name in the catalog


class Gallery:
    """Embeddings of every catalog photo, exported by the notebook, plus the "confident match" rule.

    The file also records which model produced the embeddings (``model_file``), because embeddings
    from a different model are not comparable.
    """

    def __init__(self, path: str):
        g = np.load(path, allow_pickle=True)  # our own file; names are stored as Python strings
        self.emb = g["embeddings"].astype(np.float32)
        self.files = g["files"].astype(str)
        self.rays = g["manta_id"].astype(str)
        self.names = dict(zip(self.rays, g["manta_name"].astype(str)))
        self.rule = str(g["no_match_rule"]) if "no_match_rule" in g else "score"
        self.threshold = float(g["threshold"]) if "threshold" in g else None
        self.model_file = str(g["model_file"]) if "model_file" in g else None
        # Group photo indices by ray once, so ranking is a single matrix product plus a grouped max
        self._order = np.argsort(self.rays, kind="stable")
        sorted_rays = self.rays[self._order]
        self._starts = np.r_[0, np.flatnonzero(sorted_rays[1:] != sorted_rays[:-1]) + 1]
        self._ends = np.r_[self._starts[1:], len(sorted_rays)]
        self.ray_ids = sorted_rays[self._starts]

    def __len__(self) -> int:
        return len(self.files)

    def rank(self, q: np.ndarray) -> list[Candidate]:
        """All catalog rays, best first. A ray's score is its best photo, as in the evaluation."""
        s = (self.emb @ q)[self._order]
        best = [a + int(np.argmax(s[a:b])) for a, b in zip(self._starts, self._ends)]
        ray_score = s[best]
        out = []
        for i in np.argsort(-ray_score):
            ray = self.ray_ids[i]
            out.append(Candidate(ray, self.names.get(ray, ray), float(ray_score[i]),
                                 self.files[self._order[best[i]]]))
        return out

    def ray_photos(self, q: np.ndarray, ray_id: str) -> list[tuple[str, float]]:
        """All catalog photos of one ray as (file, similarity to the query), most similar first."""
        idx = np.flatnonzero(self.rays == ray_id)
        s = self.emb[idx] @ q
        return [(str(self.files[idx[i]]), float(s[i])) for i in np.argsort(-s)]

    def is_confident(self, ranked: list[Candidate]) -> bool:
        """Apply the rule chosen on validation: "score" (top-1 score) or "margin" (top-1 minus top-2)."""
        if self.threshold is None or not ranked:
            return False
        s1 = ranked[0].score
        s2 = ranked[1].score if len(ranked) > 1 else -1.0
        signal = s1 - s2 if self.rule == "margin" else s1
        return signal >= self.threshold


def load_catalog_info(path: str) -> dict:
    """Ray details (MPRF number, sex, species, notes) keyed by manta ID, from the site's manta index."""
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {str(m.get("_mantaID")): m for m in json.load(f)}


def load_catalog_boxes(path: str) -> dict[str, tuple]:
    """Detector boxes for the catalog photos (file -> (x1, y1, x2, y2, conf) in 0-1 coordinates).

    Made by the notebook (Section 3) with the same detector; used only to show catalog photos cropped
    to the manta. Returns {} if the file is missing.
    """
    if not os.path.isfile(path):
        return {}
    with open(path, newline="") as f:
        return {r["file"]: tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2", "conf")) for r in csv.DictReader(f)}


def open_catalog_photo(image_dir: str, file: str, boxes: dict | None = None) -> Image.Image | None:
    """A catalog photo, cropped to the manta when its box is known; None if the photo is not downloaded."""
    path = os.path.join(image_dir, file)
    if not os.path.isfile(path):
        return None
    im = open_photo(path)
    box = (boxes or {}).get(file)
    return crop(im, box) if box else im


def letterbox(im: Image.Image, size: int, color=(14, 17, 23)) -> Image.Image:
    """Fit a photo inside a size x size square without stretching it, so tiles line up in a grid."""
    im = im.copy()
    im.thumbnail((size, size))
    out = Image.new("RGB", (size, size), color)
    out.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return out


@dataclass
class Prediction:
    """Everything one query produces."""
    photo: Image.Image          # shrunk photo
    box: tuple | None           # detector box, or None if no manta was found / detector off
    query: Image.Image          # the image the model saw (crop, or whole photo)
    ranked: list[Candidate]
    confident: bool
    embedding: np.ndarray = field(default=None, repr=False)  # the query's 128-number embedding


class Identifier:
    """Loads the three model files once and identifies photos."""

    def __init__(self, models_dir: str, device: str | None = None):
        self.device = device or pick_device()
        gal_path = os.path.join(models_dir, "gallery_resnet_crop.npz")
        if not os.path.isfile(gal_path):
            raise FileNotFoundError(f"{gal_path} not found. See README: Model weights.")
        self.gallery = Gallery(gal_path)
        emb_name = self.gallery.model_file or "resnet18_supcon_crop_best.pt"
        emb_path = os.path.join(models_dir, emb_name)
        if not os.path.isfile(emb_path):
            raise FileNotFoundError(f"{emb_path} not found; the gallery was made with this model. See README.")
        self.model, self.checkpoint_info = load_embedder(emb_path, self.device)
        self.model_name = emb_name
        self.detector = load_detector(os.path.join(models_dir, "detector_best.pt"))

    def identify(self, photo: Image.Image, use_detector: bool = True) -> Prediction:
        """Run the full pipeline on one photo."""
        small = shrink(photo)
        box = detect(self.detector, small) if (use_detector and self.detector is not None) else None
        query = crop(small, box) if box else small  # fall back to the whole photo, as in the notebook
        q = embed(self.model, query, self.device)
        ranked = self.gallery.rank(q)
        return Prediction(small, box, query, ranked, self.gallery.is_confident(ranked), q)
