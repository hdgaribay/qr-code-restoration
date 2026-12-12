"""Compare synthetic-only and photo-fine-tuned models on reserved G/GS identities."""

from experiments.scripts.paths import resolve_path

import argparse
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path

import cv2
import torch

from experiments.glare.otsu_thresholding import restore as restore_classical
from experiments.glare.evaluate_glare_unet import restore_unet, score
from experiments.common.qr_geometry import normalize_qr, read_with_corners
from experiments.scripts.team_photos.prepare_glare_photos import OUTPUT_DIR
from experiments.glare.glare_data import read_png
from experiments.glare.glare_unet import GlareUNet


METHODS = ("original", "method_d", "normalized_input", "synthetic_unet", "finetuned_unet",
           "d_then_synthetic", "d_then_finetuned")


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    model = GlareUNet(settings["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, settings


def print_counts(group, counts):
    total = counts["total"]
    rates = "  ".join(f"{name}={counts[name]}/{total} ({counts[name] / total:.1%})" for name in METHODS)
    print(f"{group}  {rates}  no_corners={counts['no_corners']}/{total}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo-pairs", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--finetuned", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu.")
    if not hasattr(cv2, "QRCodeDetectorAruco"):
        parser.error("This workflow requires OpenCV with QRCodeDetectorAruco")

    device = torch.device(args.device)
    baseline, baseline_settings = load_model(args.baseline, device)
    finetuned, trained_settings = load_model(args.finetuned, device)
    if baseline_settings["resolution"] != trained_settings["resolution"]:
        raise ValueError("Both models must use the same resolution for paired evaluation")
    if hashlib.sha256(args.baseline.read_bytes()).hexdigest() != trained_settings["init_checkpoint_sha256"]:
        raise ValueError("Use the synthetic checkpoint that initialized this fine-tuning run")
    split_data = (args.photo_pairs / "photo_splits.csv").read_bytes()
    if hashlib.sha256(split_data).hexdigest() != trained_settings["photo_split_sha256"]:
        raise ValueError("Photo split manifest differs from the one recorded by training")
    rows = list(csv.DictReader(io.StringIO(split_data.decode("utf-8"), newline="")))
    development_ids = {row["qr_id"] for row in rows if row["split"] in ("train", "validation")}
    test = [row for row in rows if row["split"] == "test"]
    if not test or any(row["qr_id"] in development_ids for row in test):
        raise ValueError("Test identities must be present and separate from train and validation")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    detector = cv2.QRCodeDetectorAruco()
    by_group = {}
    fields = ["group", "qr_id", "source_path", "expected_payload", "corner_source"]
    for method in METHODS:
        fields.extend((f"{method}_status", f"{method}_payload"))
    pending = args.output_dir / "decodes.csv.partial"
    with pending.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in test:
            original = read_png(resolve_path(row["source_path"]), cv2.IMREAD_COLOR)
            original_payload, original_points = read_with_corners(detector, original)
            d_payload, d_points = read_with_corners(detector, restore_classical(original))
            payloads = {"original": original_payload, "method_d": d_payload}
            corners = d_points if d_points is not None else original_points
            corner_source = "method_d" if d_points is not None else "original" if corners is not None else "none"
            expected = row["payload"]
            normalized_methods = ("normalized_input", "synthetic_unet", "finetuned_unet")
            if corners is None:
                payloads.update(dict.fromkeys(normalized_methods, ""))
            else:
                normalized = normalize_qr(original, corners, trained_settings["resolution"])
                restored_baseline = restore_unet(baseline, normalized, device, baseline_settings)
                restored_finetuned = restore_unet(finetuned, normalized, device, trained_settings)
                for method, image in zip(normalized_methods, (normalized, restored_baseline, restored_finetuned)):
                    payloads[method] = score(detector, image, expected)[1]
            payloads["d_then_synthetic"] = d_payload or payloads["synthetic_unet"]
            payloads["d_then_finetuned"] = d_payload or payloads["finetuned_unet"]

            result = {key: row[key] for key in ("group", "qr_id", "source_path")}
            result.update(expected_payload=expected, corner_source=corner_source)
            counts = by_group.setdefault(row["group"], Counter())
            counts["total"] += 1
            counts["no_corners"] += corners is None
            for method, payload in payloads.items():
                counts[method] += payload == expected
                if corners is None and (method in normalized_methods or (method.startswith("d_then_") and not d_payload)):
                    status = "no_corners"
                else:
                    status = "decoded" if payload == expected else "wrong_payload" if payload else "no_decode"
                result[f"{method}_status"] = status
                result[f"{method}_payload"] = payload
            writer.writerow(result)
    pending.rename(args.output_dir / "decodes.csv")

    print(f"Reserved test identities: {len({row['qr_id'] for row in test})}")
    for group, counts in by_group.items():
        print_counts(group, counts)
    print_counts("Overall", sum(by_group.values(), Counter()))
    print(f"Per-crop results: {args.output_dir / 'decodes.csv'}")


if __name__ == "__main__":
    main()
