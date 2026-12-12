"""Fine-tune the last DocSHRNet decoder block and output layer on aligned QR photos."""

from experiments.scripts.paths import resolve_path

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.glare.otsu_thresholding import restore as restore_classical
from experiments.glare.docshrnet_photo_experiments import OUTPUT, decode_payload, summarize, write_rows
from experiments.glare.evaluate_docshrnet import CHECKPOINT, UPSTREAM_DIR, load_backend
from experiments.common.qr_geometry import normalize_qr, read_with_corners
from experiments.scripts.synthetic.glare.generate_glare_dataset import (
    Augmentation, RealisticLighting, distort_realistic, lighting_coordinates, render_targets,
)
from experiments.glare.glare_data import read_png


RESOLUTION = 290


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def image_tensor(bgr):
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div_(255)


def make_pair(input_bgr, clean):
    if input_bgr.shape[:2] != clean.shape or clean.shape != (RESOLUTION, RESOLUTION):
        raise ValueError("Expected aligned 290×290 inputs and targets")
    target = torch.from_numpy(clean).float().div_(255).unsqueeze(0).expand(3, -1, -1)
    return image_tensor(input_bgr), target


def make_replay(count, seed, photo_payloads):
    rng = np.random.default_rng(seed)
    x, y = lighting_coordinates(RESOLUTION)
    config, lighting = Augmentation(), RealisticLighting()
    replay = []
    index = 0
    while len(replay) < count:
        index += 1
        payload = f"REPLAY-{index:06d}"
        if payload in photo_payloads:
            continue
        clean, _ = render_targets(payload, RESOLUTION)
        distorted, *_ = distort_realistic(
            clean, "smooth", index % 2 == 0, x, y, rng, config, lighting,
        )
        replay.append(make_pair(distorted, clean))
    return replay


def decode_tensor(detector, tensor, truth):
    rgb = tensor.clamp(0, 1).mul(255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return decode_payload(detector, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), truth)


@torch.inference_mode()
def evaluate_pairs(model, samples, device, detector):
    model.eval()
    loss = 0.0
    correct = 0
    for image, clean, payload in samples:
        output = model(image.unsqueeze(0).to(device))[0]
        loss += (output.clamp(0, 1) - clean.to(device)).abs().mean().item()
        correct += decode_tensor(detector, output, payload) == payload
    return loss / len(samples), correct


@torch.inference_mode()
def predict_test(model, cases, device, detector):
    model.eval()
    return [decode_tensor(detector, model(image.unsqueeze(0).to(device))[0], row["expected_payload"])
            if image is not None else "" for row, image in cases]


def prepare_test(rows, detector):
    cases = []
    for row in rows:
        image = read_png(resolve_path(row["source_path"]), cv2.IMREAD_COLOR)
        original, original_corners = read_with_corners(detector, image)
        classical, classical_corners = read_with_corners(detector, restore_classical(image))
        corners = classical_corners if classical_corners is not None else original_corners
        source = "method_d" if classical_corners is not None else "original" if corners is not None else "none"
        normalized = normalize_qr(image, corners, RESOLUTION) if corners is not None else None
        cases.append(({
            "group": row["group"], "image": row["source_path"], "qr_id": row["qr_id"],
            "expected_payload": row["payload"], "corner_source": source,
            "original": original, "method_d": classical,
            "normalized_input": decode_payload(detector, normalized, row["payload"]) if normalized is not None else "",
        }, image_tensor(normalized) if normalized is not None else None))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo-pairs", type=Path, default=Path("datasets/team_photos/generated/docshrnet_photo_pairs"))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "finetune")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--upstream-dir", type=Path, default=UPSTREAM_DIR)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--replay-pairs", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=253)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.replay_pairs < 0 or args.learning_rate <= 0:
        parser.error("Use positive epochs, batch size and learning rate, and nonnegative replay count")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    detector = cv2.QRCodeDetectorAruco()
    splits = read_rows(args.photo_pairs / "photo_splits.csv")
    by_id = {row["qr_id"]: row["split"] for row in splits}
    if any(by_id[row["qr_id"]] != row["split"] for row in splits):
        raise ValueError("Photo identities overlap across splits")
    test_rows = [row for row in splits if row["split"] == "test"]
    data = {"train": [], "validation": []}
    for row in read_rows(args.photo_pairs / "manifest.csv"):
        if row["split"] not in data or by_id[row["qr_id"]] != row["split"]:
            raise ValueError(f"Unexpected photo pair in {row['split']}: {row['qr_id']}")
        image = read_png(args.photo_pairs / row["distorted_path"], cv2.IMREAD_COLOR)
        clean = read_png(args.photo_pairs / row["clean_path"], cv2.IMREAD_GRAYSCALE)
        data[row["split"]].append((*make_pair(image, clean), row["payload"]))
    if not test_rows or not all(data.values()):
        raise ValueError("Both prepared train/validation pairs and reserved test crops are required")
    cases = prepare_test(test_rows, detector)
    replay = make_replay(args.replay_pairs, args.seed, {row["payload"] for row in splits})
    train = [(image, target) for image, target, _ in data["train"]] + replay

    args.output_dir.mkdir(parents=True, exist_ok=False)
    model, _ = load_backend(args.upstream_dir, args.checkpoint, device)
    frozen_predictions = predict_test(model, cases, device, detector)
    model.requires_grad_(False)
    model.decoders[-1].requires_grad_(True)
    model.ending.requires_grad_(True)
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.learning_rate)
    print(f"Device {device} | {len(data['train'])} aligned train photos, {len(replay)} replay pairs, "
          f"{len(data['validation'])} validation photos, {len(cases)} reserved test crops | "
          f"{sum(value.numel() for value in trainable.values()):,} trainable parameters", flush=True)

    loss, correct = evaluate_pairs(model, data["validation"], device, detector)
    history = [{"epoch": 0, "training_l1": "", "validation_l1": loss, "validation_decodes": correct}]
    print(f"Epoch 0 pretrained: validation L1 {loss:.5f}, {correct}/{len(data['validation'])} decodes", flush=True)
    best_key = None
    best_path = args.output_dir / "best_weights_delta.pth"
    shuffle = torch.Generator().manual_seed(args.seed)
    for epoch in range(1, args.epochs + 1):
        model.decoders[-1].train()
        model.ending.train()
        indices = torch.randperm(len(train), generator=shuffle).tolist()
        train_loss = 0.0
        for start in range(0, len(indices), args.batch_size):
            chosen = [train[index] for index in indices[start:start + args.batch_size]]
            image, target = (torch.stack(tensors).to(device) for tensors in zip(*chosen))
            optimizer.zero_grad(set_to_none=True)
            loss = (model(image) - target).abs().mean()
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite DocSHRNet training loss")
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(chosen)
        val_loss, correct = evaluate_pairs(model, data["validation"], device, detector)
        history.append({"epoch": epoch, "training_l1": train_loss / len(train),
                        "validation_l1": val_loss, "validation_decodes": correct})
        ranking = (correct, -val_loss)
        if best_key is None or ranking > best_key:
            best_key = ranking
            torch.save({"epoch": epoch, "weights": {name: value.detach().cpu() for name, value in trainable.items()}},
                       best_path)
        print(f"Epoch {epoch}: train L1 {train_loss / len(train):.5f}, validation L1 {val_loss:.5f}, "
              f"{correct}/{len(data['validation'])} decodes", flush=True)

    state = torch.load(best_path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, value in state["weights"].items():
            trainable[name].copy_(value)
    tuned_predictions = predict_test(model, cases, device, detector)
    rows = []
    for (row, _), frozen, tuned in zip(cases, frozen_predictions, tuned_predictions):
        rows.append({**row, "pretrained_docshrnet": frozen, "finetuned_docshrnet": tuned,
                     "d_then_pretrained": row["method_d"] or frozen,
                     "d_then_finetuned": row["method_d"] or tuned})
    methods = list(rows[0])[5:]
    write_rows(args.output_dir / "per_crop.csv", rows)
    aggregate = summarize(rows, methods)
    write_rows(args.output_dir / "aggregate.csv", aggregate)
    write_rows(args.output_dir / "history.csv", history)
    config = {**vars(args), "selected_epoch": state["epoch"], "device": str(device),
              "opencv": cv2.__version__, "resolution": RESOLUTION,
              "no_usable_corners": sum(image is None for _, image in cases),
              "train_identities": sorted(qr_id for qr_id, split in by_id.items() if split == "train"),
              "validation_identities": sorted(qr_id for qr_id, split in by_id.items() if split == "validation"),
              "test_identities": sorted(qr_id for qr_id, split in by_id.items() if split == "test")}
    (args.output_dir / "run.json").write_text(json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Selected epoch {state['epoch']} | no usable corners on {config['no_usable_corners']}/{len(cases)}", flush=True)
    for row in aggregate:
        if row["group"] == "overall":
            print(f"{row['method']}: {row['correct']}/{row['total']} ({row['percent']:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
