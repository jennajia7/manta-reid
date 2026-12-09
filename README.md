# Manta Ray Re-Identification from Belly Photos

CS5330 (Pattern Recognition and Computer Vision), Fall 2026 final project. Jenna (Yiyun) Jia, Northeastern University.

Every manta ray has a unique pattern of dark spots on its belly. Given a new belly photo, this project ranks the
five most likely rays from the Kona manta catalog (mantarays.info, 379 rays, 4,240 photos), or says
"no confident match". Three ways of comparing photos are tested on the same benchmark, all on crops from a small
manta detector (YOLOv8n):

| Method | Training | Top-1 | Top-5 | mAP@5 |
|---|---|---|---|---|
| SIFT + Lowe ratio test | none | 22.3% | 41.8% | 0.287 |
| OpenCLIP ViT-B/32 (frozen) | none | 11.4% | 40.2% | 0.211 |
| **ResNet-18 + supervised contrastive loss** | 74 rays | **59.2%** | **89.1%** | **0.706** |

Test set: 184 photos of 24 rays never seen in training, each ranked against about 280 candidate rays. The 95%
ranges, false-match rates and everything else are in [`results/`](results/) and the report
([`report/main.pdf`](report/main.pdf)).

## Repository layout

```
manta-reid/
├── README.md
├── requirements.txt            pinned packages for inference, the demo and the figures
├── predict.py                  identify every photo in a folder (one command)
├── demo_app.py                 Streamlit demo page
├── manta_reid/
│   └── pipeline.py             shared inference code: detector, crop, embedding, ranking, "confident" rule
├── scripts/
│   ├── download_photos.py      download the catalog photos and metadata from mantarays.info
│   ├── download_weights.py     download the trained model files from the GitHub release
│   └── make_figures.py         make the report figures and re-check the test numbers
├── notebooks/
│   └── MantaRayID.ipynb        full training + evaluation (Colab, T4 GPU), saved with the final run's outputs
├── annotations/
│   ├── detector_labels/        300 hand-drawn manta boxes (YOLO format) used to train the detector
│   ├── split.csv               the exact train/val/test split and query/gallery roles used in the report
│   └── catalog_boxes.csv       detector boxes for the catalog photos (made by the notebook), to show them cropped
├── results/                    final result tables (CSV + JSON) written by the notebook
├── demo_photos/                the author's own Kona dive photos (not in the catalog), for trying it out:
│                                three originals and four cropped copies (tight on the manta, or belly only)
├── report/                     LaTeX source, figures and the compiled PDF
├── models/                     (not committed) trained model files go here
└── data/                       (not committed) catalog photos go here
```

No catalog photo files and no model weights are committed (the report figures and notebook outputs show small
thumbnails of catalog photos).

## 1. Environment setup

Tested with Python 3.12 on macOS (Apple M1 Pro) for inference, and on Google Colab (T4 GPU) for training.

```bash
git clone https://github.com/jennajia7/manta-reid.git
cd manta-reid
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the packages for inference, the demo and the figures. The training notebook installs its
two extra packages itself on Colab (`open_clip_torch`, `ultralytics`); see the comment at the end of
`requirements.txt` for the versions used.

The code picks the device on its own: CUDA if available, else Apple `mps`, else CPU.

## 2. Data

The photos come from the public Kona photo index of the Manta Pacific Research Foundation (mantarays.info). They
belong to the foundation and its photographers, so they are not redistributed here; the script downloads them.

```bash
python scripts/download_photos.py              # about 2.4 GB; saves to data/manta_full/
```

This creates `data/manta_full/images/<RayName>__<photoID>.jpg`, `photos.csv` (one row per photo: ray, date, dive,
`Ident` flag), and the raw `photos_index.json` and `mantas_index.json` (ray names, sex, species, notes).
Rerunning skips photos that are already saved.

The benchmark uses the 4,240 photos flagged `Ident = 1` by the catalog. [`annotations/split.csv`](annotations/split.csv)
lists every one of them with its split (train / val / test / distractor) and role (train / query / gallery /
unused / distractor), so the exact split can be reused. The split is by ray: 74 training rays, 25 validation rays,
24 test rays, plus 256 rays with too few photos that are only used as distractors. Queries come from later dives
than the gallery photos of the same ray.

The catalog keeps changing. To get exactly the report's split, put `split.csv` in Drive as described in step 3;
the notebook then loads it instead of building a new one.

## 3. Training and reproducing the results (Colab)

Everything (split, detector, SIFT, OpenCLIP, ResNet-18 training, evaluation, bootstrap ranges, export) is in
[`notebooks/MantaRayID.ipynb`](notebooks/MantaRayID.ipynb). It is saved with the outputs of the final run, so the
numbers can be read without running it.

To run it:

1. Zip the photo folder: `cd data && zip -r manta_full.zip manta_full` (the zip must contain `manta_full/photos.csv`).
2. In Google Drive, make a folder `MyDrive/Manta/` and put in it:
   - `manta_full.zip`
   - `labels/`: the 300 `.txt` files from `annotations/detector_labels/`
   - `outputs/split.csv`: a copy of `annotations/split.csv` (optional; without it the notebook builds the same split
     with seed 42 from whatever photos you downloaded)
3. Open the notebook in Colab, choose **Runtime → Change runtime type → T4 GPU**, and **Run all**.

Settings are in the first code cell of Section 0:

| Setting | Meaning |
|---|---|
| `QUICK_TEST = True` | tiny subset and 1 epoch, to check every cell runs (a few minutes) |
| `RUN_TEST = False` | validation numbers only; this is how all choices were made |
| `RUN_TEST = True` | also evaluate on the test rays (the saved notebook has this on: it is the final run) |
| `TEMPERATURES`, `EARLY_STOP_METRICS` | SupCon temperature sweep and early-stopping metric, picked on validation. The saved run uses `['top5']`; the report's mAP@5 row (Table III) came from an earlier validation-only run with `['top5', 'mAP@5']` |
| `SEED = 42` | split, sampling and training seed |

Paths at the top of that cell (`/content/...`, `/content/drive/MyDrive/Manta`) are Colab paths; change
`DATA_DIR` and `DRIVE_DIR` to run elsewhere. Cells marked `COLAB-ONLY` mount Drive and unzip the photos.

A full run takes roughly 1.5 hours on a T4, mostly the three ResNet-18 training runs (about 70 s per epoch)
and SIFT matching. Everything is written to `MyDrive/Manta/outputs/`: `split.csv`, `boxes.csv`,
`detector_best.pt`, the ResNet-18 checkpoints, `gallery_resnet_crop.npz` and the `results_*.csv/json` tables.
Saved checkpoints are reused if the notebook is run again (to retrain from scratch, empty `outputs/` except
`split.csv`). GPU training is not bit-for-bit deterministic, so a retrained model can differ by a point or so.

Main training settings (details in the report): ResNet-18 (ImageNet) + 512–512–128 head, 320 px crops,
batches of 16 rays × 4 photos, SupCon temperature 0.1, AdamW (lr 3e-4, weight decay 1e-4), cosine schedule over at
most 30 epochs, early stopping on validation top-5 with patience 5. Detector: YOLOv8n from COCO weights, 640 px,
50 epochs on 240 labeled photos (60 for validation).

## 4. Trained weights

The three files the demo and `predict.py` need are attached to the GitHub release
[v1.0](https://github.com/jennajia7/manta-reid/releases/tag/v1.0) (about 55 MB):

```bash
python scripts/download_weights.py             # saves to models/
```

| File | What it is |
|---|---|
| `detector_best.pt` | YOLOv8n manta detector |
| `resnet18_supcon_crop_best.pt` | fine-tuned ResNet-18 embedding model (best validation epoch) |
| `gallery_resnet_crop.npz` | embeddings of all 4,240 catalog photos, ray IDs and names, and the "confident match" cutoff (0.942) |

These are the files from the final notebook run. To use your own run instead, copy the same three files from
`MyDrive/Manta/outputs/` into `models/`.

## 5. Inference on a folder of photos (one command)

```bash
python predict.py --images demo_photos --out predictions --sheets
```

For each `.jpg/.jpeg/.png/.webp` photo in `--images`, this crops the manta, embeds it, ranks all 379 catalog rays
and writes:

- `predictions/predictions.csv`: one row per photo with `verdict` (`match` / `no confident match`), the detector
  confidence, the time taken, and the name, ID and similarity of the top five rays;
- with `--sheets`, `predictions/<photo>_top5.jpg`: one row per candidate ray, with the query crop next to that
  ray's most similar catalog photos, cropped to the manta (`--per-ray N`, default 4). Seeing several photos of a
  ray makes it much easier to check a match than a single, possibly unclear, photo. Needs the catalog photos from
  step 2; without them gray boxes are drawn.

Expected output on the demo photos (about 0.1–0.6 s per photo on an M1 Pro):

```
kona_dive_1.jpg: MATCH Vinny Ray | top 5: Vinny Ray (0.988), ...
kona_dive_1_cropped_belly.jpg: no confident match | top 5: Vinny Ray (0.923), ...
kona_dive_1_cropped_tight.jpg: MATCH Vinny Ray | top 5: Vinny Ray (0.984), ...
kona_dive_2.jpg: no confident match | top 5: Koie (0.895), ...
kona_dive_3.jpg: MATCH Shea Ray | top 5: Shea Ray (0.978), ...
kona_dive_3_cropped_belly.jpg: MATCH Shea Ray | top 5: Shea Ray (0.970), ...
kona_dive_3_cropped_tight.jpg: MATCH Shea Ray | top 5: Shea Ray (0.985), ...
```

The cropped copies show that a photo already cropped to the manta works as well as the original, while a crop of
only the belly loses confidence (report, Sec. IV, "Hard cases").

Other options: `--models DIR` (default `models`), `--catalog-images DIR` (default `data/manta_full/images`),
`--boxes FILE` (default `annotations/catalog_boxes.csv`), `--no-detector` (use the whole photo). Only `models/`
is required; the catalog photos and boxes are only used for the pictures.

## 6. Demo app

```bash
streamlit run demo_app.py
```

Opens in the browser at http://localhost:8501. Upload a belly photo (or pick one of the demo photos) to see:

- the detector box, the crop the model saw, and the verdict (match / no confident match);
- **the five closest rays**, one row each, with several of that ray's catalog photos sorted by similarity to your
  photo and cropped to the manta (the sidebar sets how many, or turns cropping off);
- **a side-by-side view**: pick a candidate and step through all of its catalog photos next to yours, with the date
  and photographer of each;
- catalog details (MPRF number, sex, species, notes) for the five rays.

To see what happens with a ray that is not in the catalog, choose a ray under **Test: hide a ray from the catalog**
in the sidebar. All of that ray's catalog photos are left out, so a photo of it acts like a new ray. For example,
pick `kona_dive_1.jpg` (Vinny Ray) and hide Vinny Ray: the answer changes from a match to "no confident match".

Runs fully offline. Different folders can be given after `--`:
`streamlit run demo_app.py -- --models models --catalog data/manta_full --samples demo_photos`.

## 7. Report figures and checking the numbers

```bash
python scripts/make_figures.py
```

Rebuilds `report/figures/` from `results/` (charts) and, if the catalog photos are present, the example
figures. With only `models/` (step 4, no photo download needed) it also recomputes the test top-1, top-5 and mAP@5
from the exported embeddings and `annotations/split.csv`; it should print `top-1 59.2%, top-5 89.1%, mAP@5 0.706`,
the same as `results/results_crop_test.csv`.

It also checks how often a ray that is not in the catalog still gets a confident (wrong) name: each test query is
compared with a catalog that has its own ray removed. This needs only `models/gallery_resnet_crop.npz`. It should
print 24.5% against the evaluation gallery (the report's Table II) and 44.0% against the whole 4,240-photo
catalog the demo searches (report, Sec. IV). The 95% ranges are resampled here with a fixed seed, so the 24.5%
range can differ by a few tenths from the notebook's (12.5–37.8%).

The report is compiled with any LaTeX distribution that has IEEEtran, for example
`cd report && tectonic main.tex`.

## How it works, briefly

1. **Detect:** YOLOv8n finds the manta; the box is widened by 10% so wing tips are kept.
2. **Embed:** the crop is resized to 320×320 and mapped by the fine-tuned ResNet-18 to a 128-number unit vector.
   Training with a supervised contrastive loss pulls photos of the same ray together and pushes other rays apart.
3. **Rank:** cosine similarity to every catalog photo; a ray's score is its best-matching photo.
4. **Decide:** if the top score is at least 0.942 (set on validation for about 10% false matches) the top ray is
   reported as a match; otherwise "no confident match", and the top five are shown for a person to check.
   On test rays the cutoff gave 24.5% false matches against the test catalog and 44% against the whole catalog
   (report, Sec. IV), so always confirm a match by comparing the spots.

## Acknowledgements

Photos and identifications: Manta Pacific Research Foundation, Kona, Hawaii (mantarays.info), used for course
work only. Detector boxes were labeled by the author in makesense.ai.
