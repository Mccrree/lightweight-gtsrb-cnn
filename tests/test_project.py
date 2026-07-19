import unittest
import numpy as np
from PIL import Image
import torch
from src.data import eval_transform, track_group
from src.model import CNN


class ProjectTests(unittest.TestCase):
    def test_model(self):
        model = CNN(); output = model(torch.randn(2, 3, 48, 48))
        self.assertEqual(tuple(output.shape), (2, 43))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 37563)

    def test_preprocessing(self):
        image = Image.fromarray(np.full((20, 30, 3), 128, dtype=np.uint8))
        tensor = eval_transform()(image)
        self.assertEqual(tuple(tensor.shape), (3, 48, 48))
        self.assertTrue(0 <= float(tensor.min()) <= float(tensor.max()) <= 1)

    def test_track(self):
        self.assertEqual(track_group("00007_00029.ppm", 42), "42:00007")


if __name__ == "__main__": unittest.main()

