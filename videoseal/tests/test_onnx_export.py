# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Check that the ONNX export of the detector (scripts/export_onnx.py) gives the
same predictions as PyTorch, including with a batch size different from the
one used at export time.

Run with:
    python -m videoseal.tests.test_onnx_export
"""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import videoseal

try:
    import onnxruntime as ort
except ImportError:
    ort = None

ROOT = Path(__file__).resolve().parents[2]


def load_export_script():
    spec = importlib.util.spec_from_file_location("export_onnx", ROOT / "scripts" / "export_onnx.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(ort is None, "onnxruntime is not installed")
class TestOnnxExport(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = videoseal.load("videoseal").eval()
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.onnx_path = os.path.join(cls.tmpdir.name, "detector.onnx")
        load_export_script().export_detector(cls.model, cls.onnx_path, opset=18)
        cls.session = ort.InferenceSession(cls.onnx_path, providers=["CPUExecutionProvider"])

    @classmethod
    def tearDownClass(cls):
        cls.session = None
        cls.tmpdir.cleanup()

    @torch.no_grad()
    def test_matches_pytorch(self):
        imgs = torch.rand(3, 3, 384, 384)
        out = self.model.embed(imgs, is_video=False)
        x = F.interpolate(out["imgs_w"], size=(256, 256), mode="bilinear",
                          align_corners=False, antialias=True)

        preds_pt = self.model.detector(x).numpy()
        preds_onnx = self.session.run(None, {"imgs": x.numpy()})[0]

        self.assertEqual(preds_onnx.shape, preds_pt.shape)
        self.assertLess(np.abs(preds_onnx - preds_pt).max(), 1e-2)
        # decoded bits must be identical
        np.testing.assert_array_equal(preds_onnx[:, 1:] > 0, preds_pt[:, 1:] > 0)


if __name__ == "__main__":
    unittest.main()
