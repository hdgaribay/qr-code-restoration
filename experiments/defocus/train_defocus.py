"""Train a defocus U-Net on the saved train/validation splits, never test data."""

from experiments.scripts.paths import DEFOCUS_DATA, defocus_manifest_path

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.defocus.defocus_data import PROJECT_ROOT, create_dataloaders
from experiments.defocus.defocus_unet import DefocusUNet


def masked_bce_loss(logits, target, valid_mask):
    """Mean binary cross-entropy over original-image pixels, excluding padding."""
    if logits.shape != target.shape or logits.shape != valid_mask.shape:
        raise ValueError("Logits, target, and valid_mask must have the same shape")
    valid_pixels = valid_mask.sum()
    if valid_pixels.item() <= 0:
        raise ValueError("valid_mask contains no valid pixels")
    pixel_losses = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (pixel_losses * valid_mask).sum() / valid_pixels


def run_epoch(model, loader, device, optimizer=None, max_batches=None, log_every=0,
              memory_format=torch.contiguous_format):
    """Train or validate; aggregate loss by valid pixels, not by batch count."""
    if max_batches is not None and max_batches <= 0:
        raise ValueError("max_batches must be positive")
    training = optimizer is not None
    model.train(training)
    weighted_loss = 0.0
    valid_pixels = 0
    pairs_seen = 0
    steps = 0
    started = time.perf_counter()

    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break
            image = batch["image"].to(device=device, memory_format=memory_format)
            target = batch["target"].to(device)
            mask = batch["valid_mask"].to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(image)
            loss = masked_bce_loss(logits, target, mask)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite loss; training stopped")
            if training:
                loss.backward()
                optimizer.step()

            count = int(mask.sum().item())
            weighted_loss += loss.item() * count
            valid_pixels += count
            pairs_seen += image.shape[0]
            steps += 1
            if log_every and steps % log_every == 0:
                label = "train" if training else "validation"
                print(f"  {label} batch {steps}/{len(loader)}: "
                      f"masked BCE={weighted_loss / valid_pixels:.6f}", flush=True)

    if valid_pixels == 0:
        raise ValueError("The loader produced no valid pixels")
    return {
        "loss": weighted_loss / valid_pixels,
        "pairs": pairs_seen,
        "batches": steps,
        "valid_pixels": valid_pixels,
        "seconds": time.perf_counter() - started,
    }


def choose_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; choose cpu or auto")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable; choose cpu or auto")
    return torch.device(requested)


def save_checkpoint(path, checkpoint):
    # Replace a completed file only after its new contents have been written.
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-format", choices=["contiguous", "channels_last"],
                        default="contiguous",
                        help="Tensor storage layout; image dimensions and model are unchanged")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--train-identities", type=int)
    parser.add_argument("--validation-identities", type=int)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-validation-batches", type=int)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.epochs <= 0 or args.learning_rate <= 0 or args.threads <= 0:
        parser.error("epochs, learning-rate, and threads must be positive")
    if args.log_every < 0:
        parser.error("log-every must be nonnegative")
    for value in [args.max_train_batches, args.max_validation_batches]:
        if value is not None and value <= 0:
            parser.error("Batch limits must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    memory_format = (torch.channels_last if args.memory_format == "channels_last"
                     else torch.contiguous_format)
    train_loader, validation_loader = create_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
        image_size=args.image_size, train_identities=args.train_identities,
        validation_identities=args.validation_identities,
    )
    model_config = {"base_channels": args.base_channels}
    model = DefocusUNet(**model_config).to(device=device, memory_format=memory_format)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = args.output_dir or PROJECT_ROOT / "results" / "defocus_unet" / timestamp
    output_dir = output_dir.resolve()
    # A fresh run directory prevents accidental replacement of earlier models.
    output_dir.mkdir(parents=True, exist_ok=False)

    manifest_hashes = {}
    for split in ["train", "validation"]:
        for folder in ["splits", "pairs"]:
            path = PROJECT_ROOT / DEFOCUS_DATA / folder / f"{split}.csv"
            manifest_hashes[defocus_manifest_path(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    smoke = args.max_train_batches is not None or args.max_validation_batches is not None
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "output_dir": str(output_dir), "resolved_device": str(device),
        "torch_version": str(torch.__version__), "model": "DefocusUNet",
        "model_config": model_config, "parameter_count": sum(p.numel() for p in model.parameters()),
        "input_convention": "grayscale: black=0, white=1",
        "target_convention": "black=1, white=0",
        "loss": "binary cross entropy with logits, excluding artificial padding",
        "checkpoint_selection": "minimum validation masked BCE",
        "run_scope": "limited-batch smoke test" if smoke else "train/validation development run",
        "train_identity_count": len(train_loader.dataset.qr_ids),
        "validation_identity_count": len(validation_loader.dataset.qr_ids),
        "train_pair_count": len(train_loader.dataset),
        "validation_pair_count": len(validation_loader.dataset),
        "manifest_sha256": manifest_hashes,
        "test_set_used": False,
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Device: {device}. Model: {config['parameter_count']:,} parameters.", flush=True)
    print(f"Train: {len(train_loader.dataset)} pairs. Validation: {len(validation_loader.dataset)} pairs.", flush=True)
    print(f"Scope: {config['run_scope']}. Output: {output_dir}", flush=True)

    best_loss = float("inf")
    columns = ["epoch", "train_loss", "validation_loss", "train_pairs", "validation_pairs",
               "train_batches", "validation_batches", "train_seconds", "validation_seconds"]
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            train = run_epoch(model, train_loader, device, optimizer,
                              args.max_train_batches, args.log_every, memory_format)
            validation = run_epoch(model, validation_loader, device,
                                   max_batches=args.max_validation_batches,
                                   log_every=args.log_every, memory_format=memory_format)
            improved = validation["loss"] < best_loss
            best_loss = min(best_loss, validation["loss"])
            checkpoint = {
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "model_config": model_config, "run_config": config,
                "train_metrics": train, "validation_metrics": validation,
                "best_validation_loss": best_loss,
            }
            if improved:
                save_checkpoint(output_dir / "best.pt", checkpoint)
            save_checkpoint(output_dir / "last.pt", checkpoint)
            writer.writerow({
                "epoch": epoch, "train_loss": train["loss"], "validation_loss": validation["loss"],
                "train_pairs": train["pairs"], "validation_pairs": validation["pairs"],
                "train_batches": train["batches"], "validation_batches": validation["batches"],
                "train_seconds": train["seconds"], "validation_seconds": validation["seconds"],
            })
            file.flush()
            suffix = " (saved best)" if improved else ""
            print(f"Epoch {epoch}/{args.epochs}: train={train['loss']:.6f}, "
                  f"validation={validation['loss']:.6f}{suffix}", flush=True)
    print(f"Finished. Best validation masked BCE: {best_loss:.6f}. Test set not used.", flush=True)


if __name__ == "__main__":
    main()
