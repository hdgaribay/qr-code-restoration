"""Train the glare U-Net on synthetic pairs or fine-tune it with aligned photo pairs."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from experiments.glare.glare_data import DATASET_ROOT, load_splits
from experiments.glare.glare_unet import GlareUNet, combined_black_probability, focal_tversky


def run_epoch(model, loader, device, settings, amp, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(6, device=device)
    samples = 0
    tversky = (settings["alpha"], settings["beta"], settings["gamma"])
    with torch.set_grad_enabled(training):
        for batch in loader:
            image, clean, finder = (tensor.to(device, non_blocking=True) for tensor in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                qr_logits, finder_logits = model(image)
            qr_loss = focal_tversky(qr_logits, clean, *tversky) + 0.5 * (
                torch.nn.functional.binary_cross_entropy_with_logits(qr_logits.float(), clean)
            )
            finder_loss = focal_tversky(finder_logits, finder, *tversky) + 0.5 * (
                torch.nn.functional.binary_cross_entropy_with_logits(finder_logits.float(), finder)
            )
            loss = settings["qr_weight"] * qr_loss + settings["finder_weight"] * finder_loss
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite glare loss")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            with torch.no_grad():
                combined = combined_black_probability(qr_logits, finder_logits, settings["finder_boost"])
                fraction = (combined >= 0.5).flatten(1).float().mean(dim=1)
                count = image.shape[0]
                totals += torch.stack((loss * count, qr_loss * count, finder_loss * count,
                                       fraction.sum(), (fraction <= 0.01).sum(),
                                       (fraction >= 0.99).sum()))
                samples += count

    loss, qr_loss, finder_loss, black, white_count, black_count = totals.tolist()
    return {
        "loss": loss / samples, "qr_loss": qr_loss / samples,
        "finder_loss": finder_loss / samples, "black_fraction": black / samples,
        "near_white": int(white_count), "near_black": int(black_count), "samples": samples,
    }


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def save_history(path, history):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def save_best(path, state):
    keys = ("model", "settings", "epoch", "best_loss")
    save_checkpoint(path, {key: state[key] for key in keys})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_ROOT)
    parser.add_argument("--photo-pairs", type=Path, help="Aligned photo train/validation dataset")
    parser.add_argument("--init-checkpoint", type=Path, help="Start with weights from a pretrained checkpoint")
    parser.add_argument("--replay-pairs", type=int, default=128, help="Fixed synthetic training subset for photo fine-tuning")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume this run from last.pt")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--epochs", type=int, default=40, help="Total epochs, including completed epochs")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--seed", type=int, default=253)
    parser.add_argument("--alpha", type=float, default=0.3, help="Tversky false-positive weight")
    parser.add_argument("--beta", type=float, default=0.7, help="Tversky false-negative weight")
    parser.add_argument("--gamma", type=float, default=1.33, help="Exponent on 1 minus the Tversky score")
    parser.add_argument("--qr-weight", type=float, default=1.0)
    parser.add_argument("--finder-weight", type=float, default=0.5, help="Finder-head loss weight")
    parser.add_argument("--finder-boost", type=float, default=0.8, help="Finder probability multiplier in fusion")
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--overfit-samples", type=int, help="Fit and monitor the same fixed training mini-batch")
    args = parser.parse_args()

    positive = (args.epochs, args.batch_size, args.base_channels, args.learning_rate,
                args.alpha, args.beta, args.gamma, args.early_stop_patience)
    nonnegative = (args.workers, args.weight_decay, args.seed, args.qr_weight,
                   args.finder_weight, args.lr_patience, args.replay_pairs)
    if not all(math.isfinite(value) and value > 0 for value in positive) or not all(
        math.isfinite(value) and value >= 0 for value in nonnegative
    ):
        parser.error("Invalid training parameters. Check positive sizes, rates, and loss settings.")
    if not 0 <= args.finder_boost <= 1 or args.qr_weight + args.finder_weight == 0:
        parser.error("Require finder boost in [0, 1] and at least one nonzero loss weight")
    if args.overfit_samples is not None and not 1 <= args.overfit_samples <= args.batch_size:
        parser.error("--overfit-samples must be between 1 and the batch size")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Request a DataHub GPU or use --device cpu.")
    if args.photo_pairs and not args.init_checkpoint:
        parser.error("Photo fine-tuning requires --init-checkpoint, including when resuming")
    if args.photo_pairs and args.overfit_samples is not None:
        parser.error("Choose photo fine-tuning or the synthetic overfit check")

    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    train, validation, manifest_hash = load_splits(args.dataset)
    settings = {
        key: value for key, value in vars(args).items()
        if key not in {"dataset", "run_dir", "resume", "epochs", "workers", "device", "no_amp",
                       "photo_pairs", "init_checkpoint", "replay_pairs"}
    }
    settings.update(manifest_sha256=manifest_hash, resolution=train.resolution, amp=amp)
    if args.init_checkpoint:
        settings["init_checkpoint_sha256"] = hashlib.sha256(args.init_checkpoint.read_bytes()).hexdigest()
    if args.photo_pairs:
        photos, photo_validation, photo_hash = load_splits(args.photo_pairs)
        if photos.resolution != train.resolution:
            raise ValueError("Synthetic and photo datasets must use the same resolution")
        photo_splits = (args.photo_pairs / "photo_splits.csv").read_bytes()
        photo_rows = list(csv.DictReader(io.StringIO(photo_splits.decode("utf-8"), newline="")))
        with (args.dataset / "manifest.csv").open(newline="", encoding="utf-8") as file:
            synthetic_payloads = {row["payload"] for row in csv.DictReader(file)}
        if synthetic_payloads.intersection(row["payload"] for row in photo_rows):
            raise ValueError("Synthetic and photographed payloads must be disjoint")
        replay_count = min(args.replay_pairs, len(train))
        replay_rng = torch.Generator().manual_seed(args.seed)
        replay = torch.randperm(len(train), generator=replay_rng)[:replay_count].tolist()
        train = ConcatDataset([photos, Subset(train, replay)])
        validation = photo_validation
        settings.update(photo_manifest_sha256=photo_hash, replay_pairs=replay_count,
                        photo_split_sha256=hashlib.sha256(photo_splits).hexdigest())
        print(f"Fine-tuning on {len(photos)} photo pairs and {replay_count} synthetic replay pairs; "
              f"validating on {len(validation)} aligned photos.", flush=True)
    monitor_name = "validation"
    if args.overfit_samples is not None:
        if args.overfit_samples > len(train):
            parser.error("--overfit-samples exceeds the available training pairs")
        subset_rng = torch.Generator().manual_seed(args.seed)
        fixed_indices = torch.randperm(len(train), generator=subset_rng)[:args.overfit_samples].tolist()
        train = validation = Subset(train, fixed_indices)
        monitor_name = "overfit"
        print("Overfit mode: monitoring the same fixed training mini-batch.", flush=True)

    torch.manual_seed(args.seed)
    shuffle_rng = torch.Generator()
    loader_options = {"batch_size": args.batch_size, "num_workers": args.workers,
                      "pin_memory": device.type == "cuda", "persistent_workers": args.workers > 0}
    train_loader = DataLoader(train, shuffle=True, generator=shuffle_rng, **loader_options)
    validation_loader = DataLoader(validation, **loader_options)
    model = GlareUNet(args.base_channels).to(device)
    if args.init_checkpoint and not args.resume:
        pretrained = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if any(pretrained["settings"][key] != settings[key] for key in ("base_channels", "resolution")):
            raise ValueError("Pretrained checkpoint resolution and channel count must match the run")
        model.load_state_dict(pretrained["model"])
        del pretrained
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=args.lr_patience)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    last_path = args.run_dir / "last.pt"
    best_path = args.run_dir / "best.pt"
    history_path = args.run_dir / "history.csv"
    start_epoch, best_epoch, best_loss, history = 1, 0, float("inf"), []
    if args.resume:
        state = torch.load(last_path, map_location=device, weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Run settings or synthetic manifest changed since the last checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_epoch, best_loss, history = state["best_epoch"], state["best_loss"], state["history"]
        if state["epoch"] == best_epoch:
            save_best(best_path, state)
        elif not best_path.is_file():
            raise FileNotFoundError(best_path)
        save_history(history_path, history)
        if state["epoch"] - best_epoch >= args.early_stop_patience:
            print(f"Early stopping already reached at epoch {state['epoch']}.")
            return
        del state
    else:
        args.run_dir.mkdir(parents=True, exist_ok=False)

    print(f"Device {device}, AMP {amp}, {len(train)} training and {len(validation)} {monitor_name} pairs.",
          flush=True)
    if start_epoch > args.epochs:
        print(f"Already completed {start_epoch - 1} epochs.")
    for epoch in range(start_epoch, args.epochs + 1):
        shuffle_rng.manual_seed(args.seed + epoch)
        lr = optimizer.param_groups[0]["lr"]
        train_metrics = run_epoch(model, train_loader, device, settings, amp, optimizer, scaler)
        monitored = run_epoch(model, validation_loader, device, settings, amp)
        loss = monitored["loss"]
        scheduler.step(loss)
        improved = loss < best_loss
        if improved:
            best_epoch, best_loss = epoch, loss
        history.append({
            "epoch": epoch, "learning_rate": lr,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"{monitor_name}_{key}": value for key, value in monitored.items()},
        })
        state = {
            "epoch": epoch, "best_epoch": best_epoch, "best_loss": best_loss, "settings": settings,
            "history": history, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        }
        save_checkpoint(last_path, state)
        if improved:
            save_best(best_path, state)
        save_history(history_path, history)
        print(f"Epoch {epoch}/{args.epochs}  train {train_metrics['loss']:.5f}  "
              f"{monitor_name} {loss:.5f}  lr {lr:.2g}  best epoch {best_epoch}", flush=True)
        for label, metrics in (("train", train_metrics), (monitor_name, monitored)):
            if metrics["near_white"] or metrics["near_black"]:
                print(f"  {label} collapse check: {metrics['near_white']}/{metrics['samples']} near-white, "
                      f"{metrics['near_black']}/{metrics['samples']} near-black", flush=True)
        if epoch - best_epoch >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch}.", flush=True)
            break


if __name__ == "__main__":
    main()
