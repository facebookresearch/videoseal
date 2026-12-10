# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import numpy as np
import torch

from inference_streaming import embed_video_chunks
from videoseal.models import Videoseal


class FrameIdModel:
    """Use each key frame's pixel value as its distinguishable watermark."""

    def __init__(self, step_size, video_mode):
        self.step_size = step_size
        self.video_mode = video_mode
        self.batch_sizes = []

    def embed(self, frames, **kwargs):
        self.batch_sizes.append(len(frames))
        patterns = Videoseal._apply_video_mode(
            frames[::self.step_size], len(frames), self.step_size, self.video_mode
        )
        return {"imgs_w": patterns}


class TestStreamingEmbedding(unittest.TestCase):
    def test_streamed_frames_follow_global_step(self):
        chunk_size = 16
        for step_size, total in ((4, 32), (10, 32), (35, 74), (10000, 32)):
            for mode in ("alternate", "repeat"):
                with self.subTest(step_size=step_size, total=total, mode=mode):
                    model = FrameIdModel(step_size, mode)
                    frames = np.arange(1, total + 1, dtype=np.uint8).reshape(-1, 1, 1, 1)
                    chunks = embed_video_chunks(model, iter(frames), torch.zeros(1, 1), chunk_size)
                    actual = np.concatenate(list(chunks)).ravel()
                    expected = np.zeros(total, dtype=np.uint8)
                    if mode == "alternate":
                        expected[::step_size] = frames.ravel()[::step_size]
                    else:
                        for index in range(total):
                            expected[index] = index - index % step_size + 1
                    np.testing.assert_array_equal(actual, expected)
                    self.assertLessEqual(max(model.batch_sizes), chunk_size)
                    self.assertEqual(model.step_size, step_size)


if __name__ == "__main__":
    unittest.main()
