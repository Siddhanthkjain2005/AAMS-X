import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from .cnn import SolarCNN
from .deduplicate import deduplicate
from .images import IMAGE_SIZE, load_image
from .metrics import classification_metrics
from .records import Record, read_records
from .split import split_days
from .transformer import SolarTransformer


class SolarBenchmarkTests(unittest.TestCase):
    def test_archive_parser_ignores_publisher_duplicate_framework(self):
        with tempfile.TemporaryDirectory() as directory:
            with ZipFile(Path(directory) / "observations.zip", "w") as archive:
                archive.writestr("release/DATA/Pytorch data/TestM/Test/1BIR_20240404_081500_00.png", b"one")
                archive.writestr("release/DATA/Pytorch data/Dataset_Comparison/train/TypeII/BIR_20240404_081500_00.png", b"one")
                archive.writestr("release/DATA/Tensorflow data/Training/BIR_20240404_081500_00.png", b"one")
                records = read_records(archive)
                kept, counts = deduplicate(archive, records)
        self.assertEqual(len(records), 2)
        self.assertEqual(counts, {"label_conflicts": 0, "duplicates": 1})
        self.assertEqual((kept[0].label, kept[0].utc_date, kept[0].station), (1, "2024-04-04", "BIR"))

    def test_conflicting_identical_frames_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            with ZipFile(Path(directory) / "observations.zip", "w") as archive:
                prefix = "release/DATA/Pytorch data/Dataset_Comparison/train/"
                archive.writestr(prefix + "TypeII/BIR_20240404_081500_00.png", b"same")
                archive.writestr(prefix + "TypeIII/BIR_20240404_081501_00.png", b"same")
                kept, counts = deduplicate(archive, read_records(archive))
        self.assertFalse(kept)
        self.assertEqual(counts["label_conflicts"], 2)

    def test_split_is_reproducible_and_never_separates_stations_from_same_day(self):
        records = [Record("member", "fixture", label, str(site), f"2024-04-{day:02}")
                   for day in range(1, 21) for label in range(3) for site in range(2)]
        first, second = split_days(records), split_days(records)
        seen = set()
        for name, indices in first.items():
            np.testing.assert_array_equal(indices, second[name])
            days = {records[i].utc_date for i in indices}
            self.assertFalse(seen & days)
            seen.update(days)
        self.assertEqual(len(seen), 20)

    def test_image_shape_models_and_missing_prediction_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.png"
            Image.new("L", (128, 128), 127).save(path)
            pixels = load_image(path)
        self.assertEqual(pixels.shape, (IMAGE_SIZE, IMAGE_SIZE))
        for model in (SolarCNN(3), SolarTransformer(3)):
            with torch.inference_mode():
                result = model.eval()(torch.from_numpy(pixels[None, None]))
            self.assertEqual(tuple(result.shape), (1, 3))
            self.assertTrue(torch.isfinite(result).all())
        metrics = classification_metrics([0, 1, 2], [0, 0, 0])
        self.assertEqual(metrics["classes"]["TypeII"]["recall"], 0.0)
        self.assertAlmostEqual(metrics["accuracy"], 1 / 3)
