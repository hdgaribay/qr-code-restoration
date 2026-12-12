"""Evaluate a glare checkpoint against original crops and classical Method D."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.glare.otsu_thresholding import restore as restore_classical
from experiments.common.qr_decode import decode_payload, load_expected_payloads
from experiments.glare.glare_data import input_tensor, read_png
from experiments.glare.glare_unet import GlareUNet, combined_black_probability


METHODS = ("original", "method_d", "unet", "method_d_then_unet")


@torch.inference_mode()
def predict_heads(model, image, device, settings):
    resolution = settings["resolution"]
    height, width = image.shape[:2]
    interpolation = cv2.INTER_AREA if min(height, width) >= resolution else cv2.INTER_LINEAR
    resized = cv2.resize(image, (resolution, resolution), interpolation=interpolation)
    return model(input_tensor(resized).unsqueeze(0).to(device))


def restore_unet(model, image, device, settings):
    qr, finder = predict_heads(model, image, device, settings)
    return render_binary(qr, finder, settings["finder_boost"], image.shape[:2])


def render_binary(qr_logits, finder_logits, finder_boost, shape):
    black = combined_black_probability(qr_logits, finder_logits, finder_boost)
    binary = (black[0, 0].cpu().numpy() < 0.5).astype(np.uint8) * 255
    height, width = shape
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


def evaluate_stress(args, model, device, settings, decoder, epoch):
    root = args.stress_root
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("Expected a nonempty validation-only stress manifest")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    methods = ("clean", "control_original", "control_unet", "stress_original", "stress_unet")
    counts = Counter()
    fields = ["pair_id", "control_pair_id", "artifact_type", "targeted_finder", "expected_payload", "epoch", "decoder"]
    fields.extend(f"{method}_status" for method in methods)
    pending = args.output_dir / "decodes.csv.partial"
    with pending.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            payload = row["payload"]
            result = {key: row[key] for key in fields[:4]}
            result.update(expected_payload=payload, epoch=epoch, decoder=args.decoder)
            clean = read_png(root / row["clean_path"], cv2.IMREAD_GRAYSCALE)
            result["clean_status"] = score(decoder, clean, payload)[0]
            for label, key in (("control", "control_path"), ("stress", "distorted_path")):
                original = read_png(root / row[key], cv2.IMREAD_COLOR)
                qr, finder = predict_heads(model, original, device, settings)
                restored = render_binary(qr, finder, settings["finder_boost"], original.shape[:2])
                result[f"{label}_original_status"] = score(decoder, original, payload)[0]
                result[f"{label}_unet_status"] = score(decoder, restored, payload)[0]
                if args.save_restored:
                    folder = args.output_dir / "predictions" / row["pair_id"]
                    folder.mkdir(parents=True, exist_ok=True)
                    # Dark pixels indicate high black-finder probability, as in the debug maps.
                    probability = finder[0, 0].float().sigmoid().cpu().numpy()
                    finder_map = np.rint(255 * (1 - probability)).astype(np.uint8)
                    for name, pixels in (("restored", restored), ("finder_probability", finder_map)):
                        path = folder / f"{label}_{name}.png"
                        if not cv2.imwrite(str(path), pixels):
                            raise OSError(f"Could not write {path}")
            for method in methods:
                counts[method] += result[f"{method}_status"] == "decoded"
            writer.writerow(result)
    pending.rename(args.output_dir / "decodes.csv")
    for method in methods:
        print(f"{method}: {counts[method]}/{len(rows)} ({counts[method] / len(rows):.1%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--groups", nargs="+", default=["G", "GS", "boofcv"])
    parser.add_argument("--photo-root", type=Path, default=Path("datasets/team_photos/crops"))
    parser.add_argument("--boofcv-root", type=Path, default=Path("datasets/boofcv/crops/glare"))
    parser.add_argument("--saved-boofcv-method-d", type=Path,
                        help="Read saved BoofCV Method D PNGs from this directory")
    parser.add_argument("--expected-metadata", type=Path, default=Path("datasets/team_photos/references/metadata.csv"))
    parser.add_argument("--stress-root", type=Path, help="Evaluate a paired synthetic stress set instead of photos")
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
    if args.stress_root is not None:
        evaluate_stress(args, model, device, settings, decoder, checkpoint["epoch"])
        return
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
        if group == "boofcv" and args.saved_boofcv_method_d is not None:
            missing = [path.name for path, _ in pairs
                       if not (args.saved_boofcv_method_d / path.name).is_file()]
            if missing:
                raise FileNotFoundError(f"Missing saved Method D PNGs in {args.saved_boofcv_method_d}: {missing}")
        datasets[group] = root, pairs

    args.output_dir.mkdir(parents=True, exist_ok=False)
    photo_counts = Counter()
    photo_total = 0
    fields = ["group", "image", "expected_payload", "decoder", "checkpoint", "epoch", "method_d_image"]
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
                saved_method_d = None
                if group == "boofcv" and args.saved_boofcv_method_d is not None:
                    saved_method_d = args.saved_boofcv_method_d / path.name
                    classical = read_png(saved_method_d, cv2.IMREAD_UNCHANGED)
                    if classical.shape != original.shape[:2] or classical.dtype != np.uint8 or not np.isin(
                        classical, (0, 255)
                    ).all():
                        raise ValueError(f"Expected a same-size binary Method D PNG: {saved_method_d}")
                else:
                    classical = restore_classical(original)
                restored = restore_unet(model, original, device, settings)
                classical_bgr = cv2.cvtColor(classical, cv2.COLOR_GRAY2BGR)
                restored_after_d = restore_unet(model, classical_bgr, device, settings)
                row = {"group": group, "image": str(path), "expected_payload": expected,
                       "decoder": args.decoder, "checkpoint": str(args.checkpoint), "epoch": checkpoint["epoch"],
                       "method_d_image": str(saved_method_d) if saved_method_d is not None else ""}
                for method, pixels in zip(METHODS, (original, classical, restored, restored_after_d)):
                    status, payload = score(decoder, pixels, expected)
                    counts[method] += status == "decoded"
                    row[f"{method}_status"] = status
                    row[f"{method}_payload"] = payload
                writer.writerow(row)

                if args.save_restored:
                    relative_path = path.relative_to(root)
                    for folder, pixels in (("restored", restored),
                                           ("restored_method_d_then_unet", restored_after_d)):
                        target = args.output_dir / folder / group / relative_path
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(target), pixels):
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
