"""Build aligned real-photo train/validation pairs and reserve test identities."""

from experiments.scripts.paths import resolve_path

import argparse
import csv
from collections import Counter
from pathlib import Path
import random

import cv2
import numpy as np

from experiments.glare.otsu_thresholding import restore as restore_classical
from experiments.common.qr_geometry import BORDER, GRID, MODULES, normalize_qr, read_with_corners
from experiments.glare.glare_data import read_png


PHOTO_ROOT = Path("datasets/team_photos/crops")
METADATA = Path("datasets/team_photos/references/metadata.csv")
OUTPUT_DIR = Path("datasets/team_photos/generated/glare_photo_pairs")
PAIR_FIELDS = ("pair_id", "qr_id", "split", "payload", "distorted_path", "clean_path", "finder_mask_path")
PHOTO_FIELDS = ("group", "source_path", "qr_id", "payload", "split", "preparation", "module_agreement")


def make_targets(row, resolution):
    if row["version"] != "1" or int(row["border_modules"]) != BORDER:
        raise ValueError(f"Expected version 1 and four quiet-zone modules for {row['qr_id']}")
    source = read_png(resolve_path(row["image_path"]), cv2.IMREAD_GRAYSCALE)
    box = int(row["pixels_per_module"])
    if source.shape != (GRID * box, GRID * box):
        raise ValueError(f"Unexpected clean dimensions for {row['qr_id']}: {source.shape}")
    modules = source[box // 2::box, box // 2::box]
    if not np.isin(modules, (0, 255)).all():
        raise ValueError(f"Clean QR modules must be binary for {row['qr_id']}")
    finder = np.zeros_like(modules)
    far = BORDER + MODULES - 7
    for y, x in ((BORDER, BORDER), (BORDER, far), (far, BORDER)):
        finder[y:y + 7, x:x + 7] = 255 - modules[y:y + 7, x:x + 7]

    box = resolution // GRID
    spare = resolution - GRID * box
    padding = (spare // 2, spare - spare // 2)
    targets = []
    for grid, background in ((modules, 255), (finder, 0)):
        image = np.repeat(np.repeat(grid, box, axis=0), box, axis=1)
        targets.append(np.pad(image, padding, constant_values=background))
    return targets


def agreement(binary, target):
    box = target.shape[0] // GRID
    first = (target.shape[0] - GRID * box) // 2 + BORDER * box + box // 2
    indices = first + np.arange(MODULES) * box
    positions = np.ix_(indices, indices)
    return float(np.mean((binary[positions] < 128) == (target[positions] < 128)))


def write_png(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"Could not save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--resolution", type=int, default=290)
    parser.add_argument("--seed", type=int, default=253)
    parser.add_argument("--min-agreement", type=float, default=0.85)
    args = parser.parse_args()
    if args.resolution < GRID or not 0.5 < args.min_agreement <= 1:
        parser.error("Require resolution of at least 29 and minimum agreement in (0.5, 1]")
    if not hasattr(cv2, "QRCodeDetectorAruco"):
        parser.error("This workflow requires OpenCV with QRCodeDetectorAruco")

    with METADATA.open(newline="", encoding="utf-8") as file:
        metadata = {row["qr_id"]: row for row in csv.DictReader(file)}
    photos = [(group, path) for group in ("G", "GS")
              for path in sorted((PHOTO_ROOT / group).glob("qr_*/*.png"))]
    identities = sorted({path.parent.name for _, path in photos})
    if len(identities) < 5:
        parser.error("At least five photographed identities are required")
    if set(identities) - metadata.keys():
        raise ValueError("Every photographed identity needs clean QR metadata")
    if len({metadata[qr_id]["payload"] for qr_id in identities}) != len(identities):
        raise ValueError("Each photographed QR identity must have a distinct payload")
    random.Random(args.seed).shuffle(identities)
    holdout = max(1, round(len(identities) * 0.2))
    splits = {qr_id: "test" if i < holdout else "validation" if i < 2 * holdout else "train"
              for i, qr_id in enumerate(identities)}

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    decoder = cv2.QRCodeDetectorAruco()
    counts = Counter()
    cached_targets = {}
    with (
        (output / "manifest.csv.partial").open("x", newline="", encoding="utf-8") as pairs_file,
        (output / "photo_splits.csv.partial").open("x", newline="", encoding="utf-8") as photos_file,
    ):
        pairs = csv.DictWriter(pairs_file, fieldnames=PAIR_FIELDS)
        audit = csv.DictWriter(photos_file, fieldnames=PHOTO_FIELDS)
        pairs.writeheader()
        audit.writeheader()
        for group, path in photos:
            qr_id = path.parent.name
            split = splits[qr_id]
            reference = metadata[qr_id]
            row = {"group": group, "source_path": path.as_posix(), "qr_id": qr_id,
                   "payload": reference["payload"], "split": split, "module_agreement": ""}
            if split == "test":
                audit.writerow({**row, "preparation": "held_out"})
                counts[split, "held_out"] += 1
                continue

            original = read_png(path, cv2.IMREAD_COLOR)
            classical = restore_classical(original)
            payload, corners = read_with_corners(decoder, classical)
            status = "method_d_failed"
            if payload == reference["payload"] and corners is not None:
                if qr_id not in cached_targets:
                    cached_targets[qr_id] = make_targets(reference, args.resolution)
                clean, finder = cached_targets[qr_id]
                normalized_d = normalize_qr(classical, corners, args.resolution, cv2.INTER_NEAREST)
                match = agreement(normalized_d, clean)
                row["module_agreement"] = f"{match:.4f}"
                status = "alignment_rejected"
                if match >= args.min_agreement:
                    folder = Path(split) / qr_id
                    clean_path, mask_path = folder / "clean.png", folder / "finder_mask.png"
                    if not (output / folder).exists():
                        (output / folder).mkdir(parents=True)
                        write_png(output / clean_path, clean)
                        write_png(output / mask_path, finder)
                    pair_id = f"{group}_{qr_id}_{path.stem}"
                    distorted_path = folder / f"{pair_id}.png"
                    write_png(output / distorted_path, normalize_qr(original, corners, args.resolution))
                    pairs.writerow({
                        "pair_id": pair_id, "qr_id": qr_id, "split": split, "payload": payload,
                        "distorted_path": distorted_path.as_posix(), "clean_path": clean_path.as_posix(),
                        "finder_mask_path": mask_path.as_posix(),
                    })
                    status = "paired"
            audit.writerow({**row, "preparation": status})
            counts[split, status] += 1

    for split in ("train", "validation", "test"):
        print(split, sum(value == split for value in splits.values()), "identities",
              {key: count for (name, key), count in counts.items() if name == split})
    if not counts["train", "paired"] or not counts["validation", "paired"]:
        raise ValueError(f"Train and validation both need aligned pairs. Inspect {output}/photo_splits.csv.partial")
    (output / "photo_splits.csv.partial").rename(output / "photo_splits.csv")
    (output / "manifest.csv.partial").rename(output / "manifest.csv")


if __name__ == "__main__":
    main()
