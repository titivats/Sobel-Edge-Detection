from __future__ import annotations

import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from aurotek_edge_detection.command_line_interface import main  # noqa: E402
from aurotek_edge_detection.slot_boundary_detection import _nearest_edge_in_window  # noqa: E402


class IntrusionCliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "results"

    def create_slot(self, name, size, depth=14):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.full((size, size), 210, dtype=np.uint8)
        left = size * 4 // 10
        pixels[:, left : size * 6 // 10] = 0
        pixels[size // 3 : size // 2, left : left + depth] = 210
        self.assertTrue(cv2.imwrite(str(path), pixels))

    def measure(self, *options):
        args = ["measure", "--input", str(self.root), "--output", str(self.output), *options]
        with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()):
            self.assertEqual(main(), 0)

    def test_batch_measures_each_size_and_keeps_each_images_outputs_on_rerun(self):
        sources = [("a/slot.png", 240), ("a/slot.bmp", 400), ("b/slot.png", 720)]
        for name, size in sources:
            self.create_slot(name, size)
        for _ in range(2):
            self.measure("--mm-per-pixel", "0.05")
            with (self.output / "intrusion_measurements.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual({int(r["width_px"]) for r in rows}, {240, 400, 720})
            for row in rows:
                self.assertEqual(row["max_intrusion_side"], "left")
                self.assertEqual(float(row["max_intrusion_mm"]), 0.7)
            for folder in ("annotated", "sobel_edges"):
                files = [p for p in (self.output / folder).rglob("*.png") if p.is_file()]
                self.assertEqual(len(files), 3)
                self.assertEqual({cv2.imread(str(p)).shape[1] for p in files}, {240, 400, 720})

    def test_invalid_calibration_and_sobel_threshold_rejected_before_writing(self):
        for options in (
            ("--mm-per-pixel", "nan"),
            ("--pixels-per-mm", "inf"),
            ("--pixels-per-mm", "1e-320"),
            ("--mm-per-pixel", "0.05", "--sobel-threshold-ratio", "0"),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.measure(*options)
        self.assertFalse(self.output.exists())

    def test_failed_image_write_stops_before_csv(self):
        self.create_slot("slot.png", 400)
        with patch.object(cv2, "imwrite", return_value=False), self.assertRaises(OSError):
            self.measure("--mm-per-pixel", "0.05")
        self.assertFalse((self.output / "intrusion_measurements.csv").exists())

    def test_search_radius_excludes_distant_edges_and_includes_boundary(self):
        edges = np.array([50, 80])
        self.assertIsNone(_nearest_edge_in_window(edges, 40, 9))
        self.assertEqual(_nearest_edge_in_window(edges, 40, 10), 50)
