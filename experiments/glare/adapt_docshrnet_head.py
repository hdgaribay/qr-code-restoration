"""Compare output-layer DocSHRNet fine-tuning with identity-grouped cross-validation."""

from experiments.scripts.paths import canonical_path

import argparse
import csv
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from experiments.glare.otsu_thresholding import restore as restore_classical
from experiments.glare.docshrnet_photo_experiments import OUTPUT, PHOTO_ROOT, decode_payload, summarize, write_rows
from experiments.glare.evaluate_docshrnet import CHECKPOINT, UPSTREAM_DIR, load_backend
from experiments.common.qr_geometry import BORDER, GRID, MODULES, normalize_qr, read_with_corners
from experiments.common.qr_decode import load_expected_payloads
from experiments.scripts.synthetic.glare.generate_glare_dataset import (
    Augmentation, RealisticLighting, distort_realistic, lighting_coordinates, render_targets,
)
from experiments.glare.finetune_docshrnet import image_tensor
from experiments.glare.glare_data import read_png


BOX = 10
RESOLUTION = GRID * BOX
FOLDS = 5
RIDGES = (0.002, 0.02, 0.2)
OBJECTIVES = {
    "pixel_ridge": ("pixel", False, (1.0,)),
    "module_ridge": ("module", False, (1.0,)),
    "module_ridge_replay": ("module", True, (1.0,)),
    "pixel_ridge_damped": ("pixel", False, (0.025, 0.075, 0.15)),
    "module_ridge_replay_damped": ("module", True, (0.025, 0.075, 0.15)),
}


def state_features(model, image):
    """Keep the authors' forward pass and capture its final convolution input."""
    captured = []
    hook = model.ending.register_forward_pre_hook(lambda _layer, args: captured.append(args[0]))
    try:
        with torch.inference_mode():
            device = next(model.parameters()).device
            output = model(image_tensor(image).unsqueeze(0).to(device))
    finally:
        hook.remove()
    return captured[0][0].cpu().contiguous(), output[0].cpu().contiguous()


def design_at(features, ys, xs):
    """Sample the 3×3 neighborhoods used by the pretrained output convolution."""
    padded = F.pad(features, (1, 1, 1, 1))
    offsets = [(i, j) for i in range(3) for j in range(3)]
    patches = [padded[:, ys + i, xs + j].T for i, j in offsets]
    return F.pad(torch.stack(patches, dim=2).flatten(1), (0, 1), value=1)


def coordinates(indices):
    y, x = torch.meshgrid(indices, indices, indexing="ij")
    return y.flatten(), x.flatten()


def normal_equations(design, residual, weights=None):
    if weights is not None:
        weight = weights.sqrt().unsqueeze(1)
        design, residual = design * weight, residual * weight
    return (design.T @ design).double(), (design.T @ residual).double()


def training_statistics(features, output, clean):
    clean = torch.from_numpy(clean).float().div_(255)
    residual = clean.unsqueeze(0) - output
    ys, xs = coordinates(torch.arange(2, RESOLUTION, 6))
    pixel = normal_equations(design_at(features, ys, xs), residual[:, ys, xs].T)

    centers = torch.arange(GRID) * BOX + BOX // 2
    ys, xs = coordinates(centers)
    offsets = torch.tensor([-2, 0, 2])
    dy, dx = coordinates(offsets)
    y_samples = (ys[:, None] + dy).flatten()
    x_samples = (xs[:, None] + dx).flatten()
    design = design_at(features, y_samples, x_samples).reshape(len(ys), len(dy), -1).mean(dim=1)
    target = residual[:, y_samples, x_samples].reshape(3, len(ys), len(dy)).mean(dim=2).T
    grid_y, grid_x = coordinates(torch.arange(GRID))
    near_y = (grid_y >= BORDER) & (grid_y < BORDER + 7)
    near_x = (grid_x >= BORDER) & (grid_x < BORDER + 7)
    far_y = (grid_y >= BORDER + MODULES - 7) & (grid_y < BORDER + MODULES)
    far_x = (grid_x >= BORDER + MODULES - 7) & (grid_x < BORDER + MODULES)
    finder = (near_y & (near_x | far_x)) | (far_y & near_x)
    module = normal_equations(design, target, 1 + finder.float())
    return {"pixel": pixel, "module": module}


def render_bgr(rgb):
    quantized = rgb.clamp(0, 1).mul(255).to(torch.uint8).permute(1, 2, 0).numpy()
    return cv2.cvtColor(quantized, cv2.COLOR_RGB2BGR)


def render_grid(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    symbol = gray[BORDER * BOX:(BORDER + MODULES) * BOX, BORDER * BOX:(BORDER + MODULES) * BOX]
    means = symbol.reshape(MODULES, BOX, MODULES, BOX)[:, 2:8, :, 2:8].mean(axis=(1, 3))
    _, binary = cv2.threshold(np.rint(means).astype(np.uint8), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    quiet = np.pad(binary, BORDER, constant_values=255)
    return np.repeat(np.repeat(quiet, BOX, axis=0), BOX, axis=1)


def score_image(detector, image, truth):
    return decode_payload(detector, image, truth), decode_payload(detector, render_grid(image), truth)


def warp_crop(image, original_points, method_d_points):
    if method_d_points is not None:
        return normalize_qr(image, method_d_points, RESOLUTION), "method_d"
    if original_points is not None:
        return normalize_qr(image, original_points, RESOLUTION), "original"
    # crop_photo.py uses QR_SIZE=235, PADDING=20 and SCALE=2 on an upright printed sheet.
    if image.shape[:2] != (550, 550):
        raise ValueError("Nominal sheet alignment requires the original 550×550 crop geometry")
    lo, hi = 39.5, 509.5
    points = np.float32([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
    return normalize_qr(image, points, RESOLUTION), "sheet_layout"


def add_stats(samples):
    grams, cross = zip(*samples)
    return torch.stack(grams).sum(0), torch.stack(cross).sum(0)


def fit_delta(stats, ridge):
    gram, cross = stats
    penalty = ridge * gram.diagonal().mean()
    matrix = gram + penalty * torch.eye(len(gram), dtype=gram.dtype)
    values = torch.linalg.solve(matrix, cross).float()
    return values[:-1].T.reshape(3, -1, 3, 3).contiguous(), values[-1]


def head_adjustment(sample, delta):
    features = sample["features"].float().unsqueeze(0)
    return F.conv2d(features, *delta, padding=1)[0, :, :RESOLUTION, :RESOLUTION]


def predict(detector, sample, adjustment, scale):
    image = render_bgr(sample["output"] + scale * adjustment)
    return score_image(detector, image, sample["row"]["expected_payload"])


def fit_block(samples, replay, detector, output):
    selected, all_rows, weights = [], [], {}
    for fold in range(FOLDS):
        train = [sample for sample in samples if sample["row"]["fold"] not in (fold, (fold + 1) % FOLDS)]
        validation = [sample for sample in samples if sample["row"]["fold"] == (fold + 1) % FOLDS]
        test = [sample for sample in samples if sample["row"]["fold"] == fold]
        assert {s["row"]["qr_id"] for s in train}.isdisjoint(s["row"]["qr_id"] for s in test + validation)
        for sample in test:
            all_rows.append(sample["row"])
        for method, (key, use_replay, scales) in OBJECTIVES.items():
            stats = [sample["statistics"][key] for sample in train]
            if use_replay:
                stats += replay
            equations = add_stats(stats)
            best = None
            for ridge in RIDGES:
                delta = fit_delta(equations, ridge)
                adjustments = [head_adjustment(sample, delta) for sample in validation]
                for scale in scales:
                    scores = [predict(detector, sample, adjustment, scale)
                              for sample, adjustment in zip(validation, adjustments)]
                    direct, grid = (sum(payload == sample["row"]["expected_payload"]
                                        for payload, sample in zip(column, validation)) for column in zip(*scores))
                    # Ties favor smaller updates. All selection uses validation identities only.
                    rank = (direct, grid, -scale, ridge)
                    if best is None or rank > best[0]:
                        best = (rank, tuple(parameter * scale for parameter in delta))
            (direct, grid, negative_scale, ridge), delta = best
            selected.append({"fold": fold, "method": method, "ridge": ridge, "update_scale": -negative_scale,
                             "train_photos": len(train), "validation_photos": len(validation),
                             "validation_direct": direct, "validation_grid": grid, "test_photos": len(test)})
            weights[f"fold_{fold}_{method}"] = delta
            for sample in test:
                direct, grid = predict(detector, sample, head_adjustment(sample, delta), 1.0)
                sample["row"].update({method: direct, f"{method}_grid": grid})
        print(f"Completed fold {fold + 1}/{FOLDS}", flush=True)
    write_rows(output / "fold_selection.csv", selected)
    torch.save(weights, output / "head_deltas.pt")
    return all_rows


def load_previous(path, truth_by_id):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if any(row["expected_payload"] != truth_by_id[row["qr_id"]] for row in rows):
        raise ValueError("Payload manifest differs from the raw-DocSHRNet reference run")
    return {canonical_path(row["image"]).as_posix(): row["docshrnet"] for row in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "head_crossval")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--upstream-dir", type=Path, default=UPSTREAM_DIR)
    parser.add_argument("--raw-reference", type=Path, default=OUTPUT / "pipeline/per_crop.csv")
    parser.add_argument("--replay-pairs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=253)
    args = parser.parse_args()
    if args.replay_pairs < 1:
        parser.error("--replay-pairs must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    detector = cv2.QRCodeDetectorAruco()
    expected = load_expected_payloads(Path("datasets/team_photos/references/metadata.csv"))
    raw_reference = load_previous(args.raw_reference, expected)
    paths = [(group, path) for group in ("G", "GS") for path in sorted((PHOTO_ROOT / group).glob("qr_*/*.png"))]
    identities = sorted({path.parent.name for _, path in paths})
    if len(paths) != 80 or len(identities) != 20 or set(raw_reference) != {p.as_posix() for _, p in paths}:
        raise ValueError("Expected the same 80 photos and 20 QR identities as the full photo sweep")
    random.Random(args.seed).shuffle(identities)
    folds = {qr_id: i % FOLDS for i, qr_id in enumerate(identities)}

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    model, _ = load_backend(args.upstream_dir, args.checkpoint, device)
    samples = []
    for index, (group, path) in enumerate(paths, start=1):
        qr_id = path.parent.name
        truth = expected[qr_id]
        input_bgr = read_png(path, cv2.IMREAD_COLOR)
        original, raw_points = read_with_corners(detector, input_bgr)
        classical, d_points = read_with_corners(detector, restore_classical(input_bgr))
        aligned, geometry = warp_crop(input_bgr, raw_points, d_points)
        features, prediction = state_features(model, aligned)
        clean = read_png(Path("datasets/team_photos/references") / qr_id / f"{qr_id}.png", cv2.IMREAD_GRAYSCALE)
        if clean.shape != (RESOLUTION, RESOLUTION):
            raise ValueError(f"Unexpected target shape for {qr_id}: {clean.shape}")
        stats = training_statistics(features, prediction, clean)
        frozen, frozen_grid = score_image(detector, render_bgr(prediction), truth)
        aligned_raw, aligned_grid = score_image(detector, aligned, truth)
        samples.append({"features": features.half(), "output": prediction, "statistics": stats, "row": {
            "group": group, "image": path.as_posix(), "qr_id": qr_id, "expected_payload": truth,
            "fold": folds[qr_id], "alignment": geometry, "original": original, "method_d": classical,
            "original_then_d": original or classical, "pretrained_raw": raw_reference[path.as_posix()],
            "aligned_input": aligned_raw, "aligned_input_grid": aligned_grid,
            "pretrained_aligned": frozen, "pretrained_aligned_grid": frozen_grid,
        }})
        if index % 10 == 0:
            print(f"Extracted frozen features for {index}/80 photo crops", flush=True)

    rng = np.random.default_rng(args.seed)
    x, y = lighting_coordinates(RESOLUTION)
    lighting, config = RealisticLighting(), Augmentation()
    replay = []
    for i in range(args.replay_pairs):
        payload = f"DOC-REPLAY-{i:05d}"
        if payload in expected.values():
            raise ValueError(f"Replay payload overlaps a photo: {payload}")
        clean, _ = render_targets(payload, RESOLUTION)
        simulated, *_ = distort_realistic(clean, "smooth", i % 2 == 0, x, y, rng, config, lighting)
        features, prediction = state_features(model, simulated)
        replay.append(training_statistics(features, prediction, clean)["module"])
    print(f"Prepared {len(replay)} synthetic replay samples", flush=True)

    rows = fit_block(samples, replay, detector, output)
    for row in rows:
        for method in ("pretrained_raw", "pretrained_aligned", "pretrained_aligned_grid", *OBJECTIVES,
                       *(f"{method}_grid" for method in OBJECTIVES)):
            row[f"fallback_{method}"] = row["original_then_d"] or row[method]
        row["cascade_frozen"] = row["fallback_pretrained_raw"] or row["pretrained_aligned"]
        for method in OBJECTIVES:
            row[f"cascade_frozen_plus_{method}"] = row["cascade_frozen"] or row[method] or row[f"{method}_grid"]
    rows.sort(key=lambda row: (row["group"], row["image"]))
    metrics = summarize(rows, list(rows[0])[6:])
    write_rows(output / "per_crop.csv", rows)
    write_rows(output / "aggregate.csv", metrics)
    run = {**vars(args), "device": str(device), "opencv": cv2.__version__, "folds": folds,
           "ridge_candidates": RIDGES, "resolution": RESOLUTION,
           "objectives": OBJECTIVES,
           "checkpoint_selection": "Most validation direct decodes, then grid decodes, then smallest update scale and strongest ridge",
           "fit": "Closed-form adaptation of final 3x3 RGB convolution, penalizing changes from pretrained weights"}
    (output / "run.json").write_text(json.dumps(run, default=str, indent=2) + "\n", encoding="utf-8")
    for row in metrics:
        if row["group"] == "overall":
            print(f"{row['method']}: {row['correct']}/{row['total']} ({row['percent']:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
