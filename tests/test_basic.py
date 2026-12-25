"""Exercise the data and model paths without downloading weights or a dataset."""

import subprocess
import sys
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf
from PIL import Image

from src.data_preprocessing import get_generators
from src.model_io import save_model
from src.verify_dataset import verify_dataset


class SmokeTests(unittest.TestCase):
    def setUp(self):
        temp_dir = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(temp_dir))

    def make_dataset(self):
        image = Image.new("RGB", (2, 2), (255, 0, 0))
        for split in ("train", "valid", "test"):
            for i in range(53):
                folder = Path("data") / split / f"card-{i}"
                folder.mkdir(parents=True)
                image.save(folder / "sample.png")

    def test_missing_dataset_fails_cli(self):
        script = Path(__file__).resolve().parents[1] / "src" / "verify_dataset.py"
        run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn("data/train", run.stdout)

    def test_mismatched_labels(self):
        self.make_dataset()
        Path("data/test/card-0").rename("data/test/other")
        self.assertFalse(verify_dataset())

    def test_empty_class(self):
        self.make_dataset()
        Path("data/valid/card-0/sample.png").unlink()
        self.assertFalse(verify_dataset())

    def test_image_batch(self):
        self.make_dataset()
        self.assertTrue(verify_dataset())
        train, valid, test = get_generators()
        self.assertEqual(train.class_indices, valid.class_indices)
        self.assertEqual(train.class_indices, test.class_indices)
        images, labels = next(test)
        self.assertEqual(images.shape, (53, 200, 200, 3))
        np.testing.assert_allclose(images[0, 0, 0], [1, 0, 0])
        self.assertEqual(labels.shape, (53, 53))
        np.testing.assert_array_equal(labels.sum(axis=0), np.ones(53))
        np.testing.assert_array_equal(labels.sum(axis=1), np.ones(53))

    def test_save_and_reload_from_clean_directory(self):
        model = tf.keras.Sequential([tf.keras.Input((2,)), tf.keras.layers.Dense(3)])
        sample = tf.ones((1, 2))
        path = save_model(model, "tiny.h5")
        self.assertEqual(path, Path("results/tiny.h5"))
        loaded = tf.keras.models.load_model(path, compile=False)
        np.testing.assert_allclose(loaded(sample).numpy(), model(sample).numpy())
