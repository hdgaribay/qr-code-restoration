"""Load manifest-paired QR images for a one-channel defocus U-Net.

Input convention: 0 = black, 1 = white. Target convention: 1 = black,
0 = white, for a model returning black-foreground logits with BCEWithLogitsLoss.
Only the image tensor is a network input; payloads and IDs are scoring metadata.
"""

from experiments.scripts.paths import DEFOCUS_DATA, LEGACY_DEFOCUS_DATA, PROJECT_ROOT, canonical_path, resolve_path

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def read_manifest(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Manifest contains no examples: {path}")
    return rows


class DefocusDataset(Dataset):
    """Load image pairs lazily, keeping saved identity splits and pixel alignment.

    image_size sets the padded square size, not a resize resolution. The default
    320 accommodates the existing 290-pixel images and common U-Net downsampling.
    valid_mask is 1 over the original image and 0 over added padding. Original
    quiet-zone pixels remain in the mask. Padding uses PyTorch's order:
    (left, right, top, bottom). All returned image tensors are float32, [1,H,W].
    """

    def __init__(self, split, image_size=320, identity_limit=None,
                 project_root=PROJECT_ROOT):
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be 'train', 'validation', or 'test'")
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if identity_limit is not None and identity_limit <= 0:
            raise ValueError("identity_limit must be positive")

        self.project_root = Path(project_root).resolve()
        self.image_size = image_size
        self.split = split
        dataset_dir = resolve_path(LEGACY_DEFOCUS_DATA, self.project_root)
        identities = read_manifest(dataset_dir / "splits" / f"{split}.csv")
        locked = {row["qr_id"]: row for row in identities}
        if len(locked) != len(identities) or any(row["split"] != split for row in identities):
            raise ValueError(f"Invalid locked identity manifest for {split}")
        self.identity_ids = frozenset(locked)
        self.identity_payloads = frozenset(row["payload"] for row in identities)
        if len(self.identity_payloads) != len(identities):
            raise ValueError(f"Repeated payload in {split} identity manifest")

        rows = read_manifest(dataset_dir / "pairs" / f"{split}.csv")
        seen = set()
        for row in rows:
            qr_id = row["qr_id"]
            if row["split"] != split or qr_id not in locked:
                raise ValueError(f"Pair is outside its locked {split} identities: {qr_id}")
            reference = locked[qr_id]
            if (row["payload"] != reference["payload"]
                    or row["clean_image_path"] != reference["image_path"]
                    or row["module_path"] != reference["module_path"]):
                raise ValueError(f"Pair references do not match the identity: {qr_id}")
            radius = int(row["blur_radius_px"])
            pair_key = (qr_id, radius)
            if radius < 0 or pair_key in seen:
                raise ValueError(f"Invalid or repeated QR/radius pair: {pair_key}")
            seen.add(pair_key)
            expected_path = (
                DEFOCUS_DATA / "blurred" / split / qr_id
                / f"r{radius}" / f"{qr_id}_blur_r{radius}.png"
            )
            if canonical_path(row["blurred_image_path"]) != expected_path:
                raise ValueError(f"Blurred image path is outside its identity/split: {qr_id}")

        if {row["qr_id"] for row in rows} != set(locked):
            raise ValueError(f"Pairs do not cover all locked {split} identities")

        # A smoke-test limit selects whole identities, retaining all their radii.
        selected_ids = set(sorted(locked)[:identity_limit])
        self.rows = [row for row in rows if row["qr_id"] in selected_ids]
        self.qr_ids = frozenset(selected_ids)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(resolve_path(row["blurred_image_path"], self.project_root)) as file:
            image_pixels = np.array(file.convert("L"), dtype=np.float32)
        with Image.open(resolve_path(row["clean_image_path"], self.project_root)) as file:
            clean_pixels = np.array(file.convert("L"))

        if image_pixels.shape != clean_pixels.shape:
            raise ValueError(f"Input/target geometry differs: {row['pair_id']}")
        height, width = image_pixels.shape
        if max(height, width) > self.image_size:
            raise ValueError(
                f"{row['pair_id']} is {width}x{height}, larger than image_size="
                f"{self.image_size}. Increase padding size; no automatic resize is applied."
            )

        image = torch.from_numpy(image_pixels).unsqueeze(0) / 255.0
        target = torch.from_numpy((clean_pixels < 128).astype(np.float32)).unsqueeze(0)
        mask = torch.ones_like(target)

        left = (self.image_size - width) // 2
        right = self.image_size - width - left
        top = (self.image_size - height) // 2
        bottom = self.image_size - height - top
        padding = (left, right, top, bottom)

        return {
            "image": F.pad(image, padding, value=1.0),
            "target": F.pad(target, padding, value=0.0),
            "valid_mask": F.pad(mask, padding, value=0.0),
            "pair_id": row["pair_id"],
            "qr_id": row["qr_id"],
            "payload": row["payload"],
            "blur_radius_px": int(row["blur_radius_px"]),
            "original_size": torch.tensor([height, width]),
            "padding": torch.tensor(padding),
            "module_path": str(resolve_path(row["module_path"], self.project_root)),
        }


def seed_worker(worker_id):
    """Keep future NumPy/Python augmentations reproducible in loader workers."""
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def create_dataloaders(batch_size=8, num_workers=0, seed=42, image_size=320,
                       train_identities=None, validation_identities=None,
                       project_root=PROJECT_ROOT):
    """Return training and validation loaders. The test set is never opened."""
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative")

    train = DefocusDataset("train", image_size, train_identities, project_root)
    validation = DefocusDataset("validation", image_size, validation_identities, project_root)
    if train.identity_ids & validation.identity_ids:
        raise ValueError("Training and validation identities overlap")
    if train.identity_payloads & validation.identity_payloads:
        raise ValueError("Training and validation payloads overlap")

    options = {"batch_size": batch_size, "num_workers": num_workers,
               "worker_init_fn": seed_worker, "drop_last": False}
    if num_workers > 0:
        # Spawn is portable on macOS. Call this function inside a main guard.
        options["multiprocessing_context"] = "spawn"
    train_loader = DataLoader(
        train, shuffle=True, generator=torch.Generator().manual_seed(seed), **options
    )
    validation_loader = DataLoader(
        validation, shuffle=False, generator=torch.Generator().manual_seed(seed + 1), **options
    )
    return train_loader, validation_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-identities", type=int)
    parser.add_argument("--validation-identities", type=int)
    args = parser.parse_args()
    loaders = create_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers,
        train_identities=args.train_identities,
        validation_identities=args.validation_identities,
    )
    for name, loader in zip(("train", "validation"), loaders):
        batch = next(iter(loader))
        print(f"{name}: {len(loader.dataset.qr_ids)} identities, "
              f"{len(loader.dataset)} pairs, {len(loader)} batches")
        for key in ("image", "target", "valid_mask"):
            print(f"  {key}: {tuple(batch[key].shape)}, {batch[key].dtype}")
    print("Loader smoke check complete. No model training or test evaluation was run.")


if __name__ == "__main__":
    main()
