"""Pruebas CPU del barrido de un checkpoint, con una imagen sintetica."""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from notebooks.utils import peaks_performance as peaks


class ProbeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lmbda = torch.nn.Parameter(torch.tensor(0.1))
        self.R = SimpleNamespace(in_channels=3)
        self.seen = []

    def forward(self, x, z):
        self.seen.append((self.lmbda.item(), z.clone()))
        return torch.stack([x, x / (1 + self.lmbda)])


class PeakSweepTest(unittest.TestCase):
    def test_load_real_checkpoint_and_reject_l2_scaling(self):
        config = {
            "S": 1, "T_mode": "fixed", "T": {"init": 0.01},
            "lambda_mode": "fixed", "lambda": {"init": 0.1},
            "R": {"type": "tdv", "config": {"in_channels": 1, "num_features": 2,
                  "num_mb": 1, "num_scales": 1, "multiplier": 1}},
            "D": {"type": "poisson", "config": {"use_prox": True}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "best.pth"
            torch.save({"config": config, "model": peaks.VNet(config).state_dict()}, checkpoint)
            model, metadata = peaks.load_model(checkpoint, "cpu", train_peak=10)
            image = root / "gray.png"
            Image.fromarray(np.full((8, 8), 128, dtype=np.uint8)).save(image)
            row = peaks.evaluate_peak(model, [image], 50)
            self.assertEqual(metadata["channels"], 1)
            self.assertTrue(np.isfinite(row["psnr"]["checkpoint"]))
            config["D"]["type"] = "denoise"
            torch.save({"config": config, "model": model.state_dict()}, checkpoint)
            with self.assertRaisesRegex(ValueError, "fidelidad Poisson"):
                peaks.load_model(checkpoint, "cpu", train_peak=10)

    def run_sweep(self, root, scaled=False, fail=False):
        image = root / "image.png"
        Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8)).save(image)
        model = ProbeModel()
        output = root / ("scaled" if scaled else "unscaled")
        argv = ["peaks_performance.py", "--checkpoint", "pp10/best.pth",
                "--peaks", "50", "100", "--device", "cpu", "--output", str(output)]
        if scaled:
            argv += ["--poisson-train-peak", "10"]
        with patch("sys.argv", argv), \
             patch.object(peaks, "cbsd68_files", return_value=[image]), \
             patch.object(peaks, "load_model", return_value=(model, {})), \
             contextlib.redirect_stdout(io.StringIO()):
            if fail:
                with patch.object(peaks, "evaluate_peak", side_effect=RuntimeError("interrupted")):
                    with self.assertRaises(RuntimeError):
                        peaks.main()
                self.assertAlmostEqual(model.lmbda.item(), 0.1)
                return
            peaks.main()
        self.assertAlmostEqual(model.lmbda.item(), 0.1)
        return model, json.loads(output.with_suffix(".json").read_text()), output

    def test_scaled_unscaled_and_repeatable_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain, _, _ = self.run_sweep(root)
            scaled, report, output = self.run_sweep(root, scaled=True)
            self.assertEqual([r["peak"] for r in report["results"]], [100, 50])
            for i, expected in enumerate([1., 0.5]):
                self.assertAlmostEqual(scaled.seen[i][0], expected)
                self.assertAlmostEqual(plain.seen[i][0], 0.1)
                self.assertTrue(torch.equal(scaled.seen[i][1], plain.seen[i][1]))
            with output.with_suffix(".csv").open(newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertIn("pp10/best", reader.fieldnames)
                self.assertIn("SSIM | pp10/best", reader.fieldnames)
                self.assertEqual(len(list(reader)), 2)

    def test_restores_lambda_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_sweep(Path(tmp), scaled=True, fail=True)


if __name__ == "__main__":
    unittest.main()
