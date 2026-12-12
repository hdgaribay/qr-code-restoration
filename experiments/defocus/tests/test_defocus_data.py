"""Data-pair integrity checks using tiny fixtures, without training a model."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import RandomSampler, SequentialSampler

from experiments.defocus.defocus_data import DefocusDataset, create_dataloaders


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DefocusDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data/synthetic/defocus"
        self.clean = np.full((5, 7), 255, dtype=np.uint8)
        self.clean[1:3, 2:4] = 0
        self.blurred = self.clean.copy()
        self.blurred[1:3, 2:4] = 128
        self.pairs = {}

        for split, names in [("train", ["train_a", "train_b"]),
                             ("validation", ["val_a"])]:
            identities, pairs = [], []
            for qr_id in names:
                folder = self.data / split / qr_id
                folder.mkdir(parents=True)
                clean_path = folder / f"{qr_id}.png"
                module_path = folder / f"{qr_id}_modules.npy"
                Image.fromarray(self.clean).save(clean_path)
                np.save(module_path, self.clean < 128)
                identity = {
                    "qr_id": qr_id, "payload": qr_id.upper(), "split": split,
                    "image_path": clean_path.relative_to(self.root).as_posix(),
                    "module_path": module_path.relative_to(self.root).as_posix(),
                }
                identities.append(identity)
                for radius in (1, 2):
                    output = self.data / "blurred" / split / qr_id / f"r{radius}" / f"{qr_id}_blur_r{radius}.png"
                    output.parent.mkdir(parents=True)
                    Image.fromarray(self.blurred).save(output)
                    pairs.append({
                        "pair_id": f"{qr_id}_r{radius}", "qr_id": qr_id,
                        "payload": identity["payload"], "split": split,
                        "blur_radius_px": radius,
                        "blurred_image_path": output.relative_to(self.root).as_posix(),
                        "clean_image_path": identity["image_path"],
                        "module_path": identity["module_path"],
                    })
            self.pairs[split] = pairs
            write_csv(self.data / "splits" / f"{split}.csv", identities)
            write_csv(self.data / "pairs" / f"{split}.csv", pairs)

    def dataset(self, **kwargs):
        return DefocusDataset("train", project_root=self.root, image_size=8, **kwargs)

    def test_alignment_polarity_and_padding_mask(self):
        sample = self.dataset()[0]
        self.assertEqual(tuple(sample["image"].shape), (1, 8, 8))
        self.assertEqual(sample["image"].dtype, torch.float32)
        self.assertEqual(sample["target"].dtype, torch.float32)
        self.assertEqual(sample["padding"].tolist(), [0, 1, 1, 2])
        self.assertEqual(sample["original_size"].tolist(), [5, 7])
        np.testing.assert_allclose(sample["image"][0, 1:6, :7].numpy(), self.blurred / 255.0)
        np.testing.assert_array_equal(sample["target"][0, 1:6, :7].numpy(), self.clean < 128)
        self.assertEqual(sample["valid_mask"].sum().item(), 35)
        self.assertEqual(sample["target"].sum().item(), 4)
        self.assertEqual(sample["image"][0, 0, 0].item(), 1)
        self.assertEqual(sample["target"][0, 0, 0].item(), 0)
        self.assertEqual(sample["valid_mask"][0, 0, 0].item(), 0)

        # Arbitrarily bad logits in the artificial border must not affect loss.
        logits = torch.where(sample["valid_mask"] == 0, 100.0, 0.0)
        loss_map = F.binary_cross_entropy_with_logits(logits, sample["target"], reduction="none")
        masked_loss = (loss_map * sample["valid_mask"]).sum() / sample["valid_mask"].sum()
        self.assertAlmostEqual(masked_loss.item(), float(np.log(2)), places=6)

    def test_identity_limit_keeps_all_variants(self):
        dataset = self.dataset(identity_limit=1)
        self.assertEqual(dataset.qr_ids, {"train_a"})
        self.assertEqual(len(dataset), 2)
        self.assertEqual({r["blur_radius_px"] for r in dataset.rows}, {"1", "2"})

    def test_loaders_split_sampling_and_reproducibility(self):
        train, validation = create_dataloaders(batch_size=2, image_size=8, project_root=self.root)
        self.assertIsInstance(train.sampler, RandomSampler)
        self.assertIsInstance(validation.sampler, SequentialSampler)
        self.assertFalse(train.dataset.identity_ids & validation.dataset.identity_ids)
        self.assertFalse(train.drop_last)
        self.assertFalse(validation.drop_last)
        self.assertEqual(tuple(next(iter(validation))["image"].shape), (2, 1, 8, 8))
        first, _ = create_dataloaders(batch_size=2, image_size=8, project_root=self.root)
        second, _ = create_dataloaders(batch_size=2, image_size=8, project_root=self.root)
        self.assertEqual([b["pair_id"] for b in first], [b["pair_id"] for b in second])
        # This fixture has no test files: building train/validation must not need them.

    def test_reject_wrong_split_label(self):
        self.pairs["train"][0]["split"] = "test"
        write_csv(self.data / "pairs/train.csv", self.pairs["train"])
        with self.assertRaisesRegex(ValueError, "outside its locked"):
            self.dataset()

    def test_reject_wrong_target_and_input_paths(self):
        original = self.pairs["train"][0].copy()
        self.pairs["train"][0]["clean_image_path"] = self.pairs["validation"][0]["clean_image_path"]
        write_csv(self.data / "pairs/train.csv", self.pairs["train"])
        with self.assertRaisesRegex(ValueError, "references do not match"):
            self.dataset()
        self.pairs["train"][0] = original
        self.pairs["train"][0]["blurred_image_path"] = self.pairs["validation"][0]["blurred_image_path"]
        write_csv(self.data / "pairs/train.csv", self.pairs["train"])
        with self.assertRaisesRegex(ValueError, "outside its identity/split"):
            self.dataset()

    def test_reject_duplicate_pair(self):
        self.pairs["train"].append(self.pairs["train"][0])
        write_csv(self.data / "pairs/train.csv", self.pairs["train"])
        with self.assertRaisesRegex(ValueError, "repeated QR/radius"):
            self.dataset()

    def test_reject_mismatched_or_oversized_geometry(self):
        sample = self.pairs["train"][0]
        clean_path = self.root / sample["clean_image_path"]
        Image.new("L", (6, 5), 255).save(clean_path)
        with self.assertRaisesRegex(ValueError, "geometry differs"):
            self.dataset()[0]
        Image.fromarray(self.clean).save(clean_path)
        dataset = DefocusDataset("train", image_size=4, project_root=self.root)
        with self.assertRaisesRegex(ValueError, "no automatic resize"):
            dataset[0]


if __name__ == "__main__":
    unittest.main()
