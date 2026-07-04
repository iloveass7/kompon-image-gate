"""
build_gate_dataset.py  —  Kapuni Model 0
Assemble a 3-class ImageFolder dataset for the image gate.

Classes: building_surface (accept), road_or_pavement (reject), other (reject).

Usage (point each flag at a folder; each is searched recursively for images):
    python build_gate_dataset.py \
        --building /path/to/HRCDS /path/to/ozgenel_negative /path/to/sdnet_walls \
        --road     /path/to/RDD2022 \
        --other    /path/to/coco_val2017 \
        --per-class 2500 --output gate_dataset
"""
import argparse, random, shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES = ["building_surface", "road_or_pavement", "other"]


def collect(dirs):
    files = []
    for d in dirs or []:
        for p in Path(d).rglob("*"):
            if p.suffix.lower() in IMG_EXTS:
                files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--building", nargs="+", required=True)
    ap.add_argument("--road", nargs="+", required=True)
    ap.add_argument("--other", nargs="+", required=True)
    ap.add_argument("--per-class", type=int, default=2500)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--output", default="gate_dataset")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    sources = {"building_surface": args.building, "road_or_pavement": args.road, "other": args.other}
    out = Path(args.output)

    for cls in CLASSES:
        files = collect(sources[cls])
        if not files:
            raise SystemExit(f"no images found for class '{cls}' in {sources[cls]}")
        random.shuffle(files)
        files = files[:args.per_class]
        n_val = int(len(files) * args.val_frac)
        splits = {"val": files[:n_val], "train": files[n_val:]}
        for split, rows in splits.items():
            dst = out / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(rows):
                shutil.copy2(src, dst / f"{cls}_{i:05d}{src.suffix.lower()}")
        print(f"{cls:18s} train={len(splits['train'])} val={len(splits['val'])}")

    print(f"\ndataset written to {out.resolve()}")


if __name__ == "__main__":
    main()
