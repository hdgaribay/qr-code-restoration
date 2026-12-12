"""Evaluate DocSHRNet fallbacks, gamma, and small photo fine-tuning pilots."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.glare.otsu_thresholding import restore as restore_classical
from experiments.glare.evaluate_docshrnet import CHECKPOINT, UPSTREAM_DIR, load_backend, restore_bgr
from experiments.glare.evaluate_glare_unet import score
from experiments.common.qr_decode import load_expected_payloads
from experiments.glare.glare_data import read_png


PHOTO_ROOT = Path("datasets/team_photos/crops")
OUTPUT = Path("results/docshrnet_photo_experiments")


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def decode_payload(detector, image, expected):
    return score(detector, image, expected)[1]


def summarize(rows, methods):
    results = []
    for group in ("G", "GS", "overall"):
        subset = [row for row in rows if row["group"] == group or group == "overall"]
        if not subset:
            continue
        for method in methods:
            correct = sum(row[method] == row["expected_payload"] for row in subset)
            results.append({"group": group, "method": method, "correct": correct,
                            "total": len(subset), "percent": round(100 * correct / len(subset), 3)})
    return results


def pipeline(model, infer_image, device, output):
    expected = load_expected_payloads(Path("datasets/team_photos/references/metadata.csv"))
    detector = cv2.QRCodeDetectorAruco()
    lookup = {gamma: np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
              for gamma in (1.5, 2.0)}
    rows = []
    for group in ("G", "GS"):
        paths = sorted((PHOTO_ROOT / group).glob("qr_*/*.png"))
        if not paths:
            raise FileNotFoundError(PHOTO_ROOT / group)
        for index, path in enumerate(paths, start=1):
            truth = expected[path.parent.name]
            original = read_png(path, cv2.IMREAD_COLOR)
            restored = restore_bgr(model, original, path, device, infer_image)
            raw = decode_payload(detector, original, truth)
            classical = decode_payload(detector, restore_classical(original), truth)
            doc = decode_payload(detector, restored, truth)
            gamma = {f"doc_gamma_{value:g}": decode_payload(detector, cv2.LUT(restored, lut), truth)
                     for value, lut in lookup.items()}
            rows.append({"group": group, "image": path.as_posix(), "qr_id": path.parent.name,
                         "expected_payload": truth, "original": raw, "method_d": classical,
                         "docshrnet": doc, **gamma,
                         "original_then_d": raw or classical,
                         "d_then_docshrnet": classical or doc,
                         "original_then_d_then_docshrnet": raw or classical or doc})
            if index % 10 == 0 or index == len(paths):
                print(f"{group} {index}/{len(paths)}", flush=True)
    methods = list(rows[0])[4:]
    write_rows(output / "per_crop.csv", rows)
    write_rows(output / "aggregate.csv", summarize(rows, methods))
    print("Exact-payload counts:", Counter({method: sum(r[method] == r["expected_payload"] for r in rows)
                                           for method in methods}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "pipeline")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--upstream-dir", type=Path, default=UPSTREAM_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Device {device}, OpenCV {cv2.__version__}, checkpoint {args.checkpoint}", flush=True)
    model, helper = load_backend(args.upstream_dir, args.checkpoint, device)
    pipeline(model, helper, device, args.output_dir)


if __name__ == "__main__":
    main()
