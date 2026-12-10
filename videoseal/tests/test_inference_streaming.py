# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import numpy as np
import torch

from inference_streaming import embed_video_chunks, embed_video_clip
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
            frames[:: self.step_size], len(frames), self.step_size, self.video_mode
        )
        return {"imgs_w": patterns}


class FramePatternEmbedder(torch.nn.Module):
    yuv = False

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.4))

    def forward(self, frames, messages):
        return frames * self.scale + messages[:, :, None, None]


class FrameAttenuation(torch.nn.Module):
    def heatmaps(self, frames):
        return frames.mean(dim=1, keepdim=True)


class TestStreamingEmbedding(unittest.TestCase):
    def test_streamed_frames_follow_global_step(self):
        cases = ((16, 4, 33), (16, 10, 32), (16, 35, 74), (16, 10000, 32), (1, 3, 8))
        for chunk_size, step_size, total in cases:
            for mode in ("alternate", "repeat"):
                with self.subTest(
                    chunk_size=chunk_size, step_size=step_size, mode=mode
                ):
                    model = FrameIdModel(step_size, mode)
                    frames = np.arange(1, total + 1, dtype=np.uint8).reshape(
                        -1, 1, 1, 1
                    )
                    chunks = embed_video_chunks(
                        model, iter(frames), torch.zeros(1, 1), chunk_size
                    )
                    actual = np.concatenate(list(chunks)).ravel()
                    expected = np.zeros(total, dtype=np.uint8)
                    if mode == "alternate":
                        expected[::step_size] = frames.ravel()[::step_size]
                    else:
                        for index in range(total):
                            expected[index] = index - index % step_size + 1
                    np.testing.assert_array_equal(actual, expected)
                    self.assertLessEqual(max(model.batch_sizes), max(2, chunk_size))
                    self.assertEqual(model.step_size, step_size)

    def test_existing_chunk_output_is_preserved(self):
        frames = np.arange(1, 34, dtype=np.uint8).reshape(-1, 1, 1, 1)
        message = torch.zeros(1, 1)
        for mode in ("repeat", "alternate"):
            step_size = 4
            with self.subTest(mode=mode):
                model = FrameIdModel(step_size, mode)
                expected = np.concatenate(
                    [
                        embed_video_clip(model, frames[start : start + 16], message)
                        for start in range(0, len(frames), 16)
                    ]
                )
                actual = np.concatenate(
                    list(embed_video_chunks(model, iter(frames), message, 16))
                )
                np.testing.assert_array_equal(actual, expected)

    def test_streamed_interpolation_matches_whole_clip(self):
        rng = np.random.default_rng(5)
        frames = rng.integers(0, 256, size=(74, 6, 8, 3), dtype=np.uint8)
        msg = torch.tensor([[0.1]])
        for step_size in (1, 4, 10, 35, 10000):
            with self.subTest(step_size=step_size):
                model = Videoseal(
                    embedder=FramePatternEmbedder(),
                    detector=None,
                    augmenter=None,
                    attenuation=FrameAttenuation(),
                    img_size=4,
                    chunk_size=len(frames),
                    step_size=step_size,
                    video_mode="interpolate",
                )
                expected = embed_video_clip(model, frames, msg)
                key_frames = iter(frames[::step_size]) if step_size > 1 else None
                chunks = list(
                    embed_video_chunks(model, iter(frames), msg, 16, key_frames)
                )
                self.assertLessEqual(max(map(len, chunks)), 16)
                actual = np.concatenate(chunks)
                np.testing.assert_allclose(actual.astype(int), expected, atol=1, rtol=0)


if __name__ == "__main__":
    unittest.main()
