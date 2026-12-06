"""Evaluate a glare checkpoint against original crops and classical Method D."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from src.classical.otsu_thresholding import restore as restore_classical
from src.evaluation.qr_decode import decode_payload, load_expected_payloads
from src.ml.glare_data import input_tensor, read_png
from src.ml.glare_unet import GlareUNet, combined_black_probability


METHODS = ("original", "method_d", "unet")


@torch.inference_mode()
def restore_unet(model, image, device, settings):
    resolution = settings["resolution"]
    height, width = image.shape[:2]
    interpolation = cv2.INTER_AREA if min(height, width) >= resolution else cv2.INTER_LINEAR
    resized = cv2.resize(image, (resolution, resolution), interpolation=interpolation)
    qr_logits, finder_logits = model(input_tensor(resized).unsqueeze(0).to(device))
    black = combined_black_probability(qr_logits, finder_logits, settings["finder_boost"])
    binary = (black[0, 0].cpu().numpy() < 0.5).astype(np.uint8) * 255
    return cv2.resize(binary, (width, height), interpolation=cv2.INTER_NEAREST)


def score(decoder, pixels, expected):
    try:
        payload = decode_payload(decoder, pixels)
    except (cv2.error, UnicodeDecodeError):
        return "decoder_error", ""
    if not payload:
        return "no_decode", ""
    return ("decoded" if expected is None or payload == expected else "wrong_payload"), payload


def print_rates(label, counts, total):
    rates = [f"{key}={counts[key]}/{total} ({100 * counts[key] / total:.1f}%)" for key in METHODS]
    print(f"{label}  " + "  ".join(rates), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--groups", nargs="+", default=["G", "GS", "boofcv"])
    parser.add_argument("--photo-root", type=Path, default=Path("images/cropped_photos"))
    parser.add_argument("--boofcv-root", type=Path, default=Path("images/boofcv_cropped/glare"))
    parser.add_argument("--expected-metadata", type=Path, default=Path("images/clean/metadata.csv"))
    parser.add_argument("--decoder", choices=("aruco", "default"), default="aruco")
    parser.add_argument("--save-restored", action="store_true", help="Also write the U-Net PNGs")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Request a DataHub GPU or use --device cpu.")
    if len(set(args.groups)) != len(args.groups) or any(
        Path(group).name != group or group in {".", ".."} for group in args.groups
    ):
        parser.error("Use distinct group names such as G, GS, and boofcv")
    if args.decoder == "aruco" and not hasattr(cv2, "QRCodeDetectorAruco"):
        parser.error("Install OpenCV with QRCodeDetectorAruco or pass --decoder default.")

    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    settings = checkpoint["settings"]
    model = GlareUNet(settings["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    decoder = cv2.QRCodeDetectorAruco() if args.decoder == "aruco" else cv2.QRCodeDetector()
    expected_payloads = load_expected_payloads(args.expected_metadata) if any(
        group != "boofcv" for group in args.groups
    ) else {}

    datasets = {}
    for group in args.groups:
        if group == "boofcv":
            root = args.boofcv_root
            pairs = [(path, None) for path in sorted(root.glob("*_qr*.png"))]
        else:
            root = args.photo_root / group
            pairs = [(path, expected_payloads[path.parent.name])
                     for path in sorted(root.glob("qr_*/*.png"))]
        if not pairs:
            raise FileNotFoundError(f"No evaluation crops found in {root}")
        datasets[group] = root, pairs

    args.output_dir.mkdir(parents=True, exist_ok=False)
    photo_counts = Counter()
    photo_total = 0
    fields = ["group", "image", "expected_payload", "decoder", "checkpoint", "epoch"]
    for method in METHODS:
        fields.extend((f"{method}_status", f"{method}_payload"))

    pending = args.output_dir / "decodes.csv.partial"
    with pending.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for group, (root, pairs) in datasets.items():
            counts = Counter()
            for path, expected in pairs:
                original = read_png(path, cv2.IMREAD_COLOR)
                restored = restore_unet(model, original, device, settings)
                row = {"group": group, "image": str(path), "expected_payload": expected,
                       "decoder": args.decoder, "checkpoint": str(args.checkpoint), "epoch": checkpoint["epoch"]}
                for method, pixels in zip(METHODS, (original, restore_classical(original), restored)):
                    status, payload = score(decoder, pixels, expected)
                    counts[method] += status == "decoded"
                    row[f"{method}_status"] = status
                    row[f"{method}_payload"] = payload
                writer.writerow(row)

                if args.save_restored:
                    target = args.output_dir / "restored" / group / path.relative_to(root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(target), restored):
                        raise OSError(f"Could not write {target}")

            criterion = "nonempty decode" if group == "boofcv" else "exact payload"
            print_rates(f"{group} ({criterion})", counts, len(pairs))
            if group != "boofcv":
                photo_counts.update(counts)
                photo_total += len(pairs)

    if photo_total:
        print_rates("Photos overall (exact payload)", photo_counts, photo_total)
    pending.rename(args.output_dir / "decodes.csv")


if __name__ == "__main__":
    main()
