"""Read the synthetic glare manifest and load aligned PNGs on demand."""

import csv
import hashlib
import io
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset


DATASET_ROOT = Path("datasets/synthetic/generated/glare")
IMAGE_FIELDS = ("distorted_path", "clean_path", "finder_mask_path")


def read_png(path, flag):
    pixels = cv2.imread(str(path), flag)
    if pixels is None:
        raise OSError(f"Could not read {path}")
    return pixels


def input_tensor(bgr):
    """Use the minimum color channel, as in the classical glare method."""
    return torch.from_numpy(bgr.min(axis=2)).unsqueeze(0).float().div_(255)


class GlareDataset(Dataset):
    def __init__(self, rows, resolution):
        self.rows = rows
        self.resolution = resolution

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image_path, clean_path, finder_path = self.rows[index]
        image = read_png(image_path, cv2.IMREAD_COLOR)
        clean = read_png(clean_path, cv2.IMREAD_GRAYSCALE)
        finder = read_png(finder_path, cv2.IMREAD_GRAYSCALE)
        size = (self.resolution, self.resolution)
        if image.shape[:2] != size or clean.shape != size or finder.shape != size:
            raise ValueError(f"Expected aligned {size} PNGs for {image_path}")
        return (
            input_tensor(image),
            torch.from_numpy(clean < 128).unsqueeze(0).float(),
            torch.from_numpy(finder >= 128).unsqueeze(0).float(),
        )


def load_splits(root):
    root = root.resolve()
    manifest = (root / "manifest.csv").read_bytes()
    records = csv.DictReader(io.StringIO(manifest.decode("utf-8"), newline=""))
    required = {"pair_id", "qr_id", "payload", "split", *IMAGE_FIELDS}
    if not required.issubset(records.fieldnames or ()):
        raise ValueError(f"Missing manifest columns: {required - set(records.fieldnames or ())}")

    rows = {"train": [], "validation": []}
    identities, payload_owners = {}, {}
    pairs, distorted_paths = set(), set()
    for row in records:
        if any(not row[key] for key in required) or row["split"] not in rows:
            raise ValueError(f"Invalid manifest row at line {records.line_num}")
        split, qr_id, payload = row["split"], row["qr_id"], row["payload"]
        paths = tuple((root / row[key]).resolve() for key in IMAGE_FIELDS)
        if any(Path(row[key]).is_absolute() for key in IMAGE_FIELDS) or any(
            not path.is_relative_to(root / split / qr_id) or not path.is_relative_to(root)
            for path in paths
        ):
            raise ValueError(f"Paths must belong to {split}/{qr_id} within the synthetic dataset")
        identity = (split, payload, *paths[1:])
        if identities.setdefault(qr_id, identity) != identity:
            raise ValueError(f"QR identity has inconsistent split or targets: {qr_id}")
        if payload_owners.setdefault(payload, qr_id) != qr_id:
            raise ValueError(f"Payload is assigned to multiple QR identities: {payload}")
        if row["pair_id"] in pairs or paths[0] in distorted_paths:
            raise ValueError(f"Repeated pair or distorted image: {row['pair_id']}")
        pairs.add(row["pair_id"])
        distorted_paths.add(paths[0])
        rows[split].append(paths)

    if not all(rows.values()):
        raise ValueError("Both train and validation must contain pairs")
    height, width = read_png(rows["train"][0][0], cv2.IMREAD_GRAYSCALE).shape
    if height != width or height < 8:
        raise ValueError("The model expects square synthetic crops at least 8×8")
    return (
        GlareDataset(rows["train"], height), GlareDataset(rows["validation"], height),
        hashlib.sha256(manifest).hexdigest(),
    )
