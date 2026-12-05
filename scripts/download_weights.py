"""Download the trained model files from this repository's GitHub release into models/.

    python scripts/download_weights.py [--tag v1.0] [--out models]

Files (about 55 MB in total):
  detector_best.pt               YOLOv8n manta detector
  resnet18_supcon_crop_best.pt   fine-tuned ResNet-18 (supervised contrastive loss, temperature 0.1)
  gallery_resnet_crop.npz        embeddings of all 4,240 catalog photos + the "confident match" cutoff
"""
import argparse
import os
import urllib.request

REPO = "jennajia7/manta-reid"
FILES = ["detector_best.pt", "resnet18_supcon_crop_best.pt", "gallery_resnet_crop.npz"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tag", default="v1.0", help="release tag")
    p.add_argument("--out", default="models", help="where to save the files")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in FILES:
        dest = os.path.join(args.out, name)
        if os.path.exists(dest):
            print(f"{dest} already exists, skipping")
            continue
        url = f"https://github.com/{REPO}/releases/download/{args.tag}/{name}"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, dest + ".part")
        os.replace(dest + ".part", dest)  # only keep complete files
    print("Done:", ", ".join(FILES))


if __name__ == "__main__":
    main()
