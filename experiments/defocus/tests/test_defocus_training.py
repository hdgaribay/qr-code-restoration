"""Check model shape, masked gradients, and training/validation behavior."""

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.defocus.defocus_unet import DefocusUNet
from experiments.defocus.train_defocus import masked_bce_loss, run_epoch, save_checkpoint


class DefocusTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_unet_shape_logits_and_gradient(self):
        model = DefocusUNet(base_channels=4)
        for height, width in [(32, 32), (31, 35)]:
            logits = model(torch.rand(2, 1, height, width))
            self.assertEqual(tuple(logits.shape), (2, 1, height, width))
        # The head returns logits without a sigmoid: its bias can exceed 1.
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.fill_(3)
        logits = model(torch.rand(1, 1, 32, 32))
        self.assertTrue(torch.all(logits == 3))
        loss = masked_bce_loss(logits, torch.zeros_like(logits), torch.ones_like(logits))
        loss.backward()
        self.assertGreater(model.output.bias.grad.abs().sum().item(), 0)

    def test_mask_excludes_padding_values_and_gradients(self):
        logits = torch.tensor([[[[0.0, 100.0], [-100.0, 0.0]]]], requires_grad=True)
        target = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
        mask = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
        loss = masked_bce_loss(logits, target, mask)
        self.assertAlmostEqual(loss.item(), 0.69314718, places=6)
        loss.backward()
        self.assertEqual(logits.grad[0, 0, 0, 1].item(), 0)
        self.assertEqual(logits.grad[0, 0, 1, 0].item(), 0)
        self.assertLess(logits.grad[0, 0, 0, 0].item(), 0)
        self.assertGreater(logits.grad[0, 0, 1, 1].item(), 0)
        with self.assertRaisesRegex(ValueError, "no valid pixels"):
            masked_bce_loss(logits, target, torch.zeros_like(mask))
        with self.assertRaisesRegex(ValueError, "same shape"):
            masked_bce_loss(logits, target[..., :1], mask)

    def test_training_changes_weights_validation_does_not(self):
        torch.manual_seed(1)
        model = DefocusUNet(base_channels=4)
        examples = [{"image": torch.ones(1, 16, 16),
                     "target": torch.zeros(1, 16, 16),
                     "valid_mask": torch.ones(1, 16, 16)} for _ in range(3)]
        loader = DataLoader(examples, batch_size=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        trained = run_epoch(model, loader, torch.device("cpu"), optimizer)
        self.assertEqual(trained["pairs"], 3)
        self.assertEqual(trained["batches"], 2)
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in model.state_dict().items()))
        before = {k: v.clone() for k, v in model.state_dict().items()}
        validated = run_epoch(model, loader, torch.device("cpu"))
        self.assertEqual(validated["pairs"], 3)
        self.assertFalse(model.training)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in model.state_dict().items()))

    def test_epoch_loss_is_weighted_by_valid_pixels(self):
        examples = [
            {"image": torch.zeros(1, 1, 2), "target": torch.zeros(1, 1, 2),
             "valid_mask": torch.tensor([[[1.0, 0.0]]])},
            {"image": torch.full((1, 1, 2), 2.0), "target": torch.zeros(1, 1, 2),
             "valid_mask": torch.ones(1, 1, 2)},
        ]
        result = run_epoch(nn.Identity(), DataLoader(examples, batch_size=1), torch.device("cpu"))
        expected = (torch.nn.functional.softplus(torch.tensor(0.0)).item()
                    + 2 * torch.nn.functional.softplus(torch.tensor(2.0)).item()) / 3
        self.assertAlmostEqual(result["loss"], expected, places=6)
        limited = run_epoch(nn.Identity(), DataLoader(examples), torch.device("cpu"), max_batches=1)
        self.assertEqual(limited["pairs"], 1)

    def test_checkpoint_reloads_same_predictions(self):
        model = DefocusUNet(base_channels=4).eval()
        image = torch.rand(1, 1, 16, 16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            save_checkpoint(path, {"model_state_dict": model.state_dict(),
                                   "model_config": {"base_channels": 4}})
            saved = torch.load(path, map_location="cpu", weights_only=True)
            restored = DefocusUNet(**saved["model_config"]).eval()
            restored.load_state_dict(saved["model_state_dict"])
            with torch.no_grad():
                self.assertTrue(torch.equal(model(image), restored(image)))


if __name__ == "__main__":
    unittest.main()
