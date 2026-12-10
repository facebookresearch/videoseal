# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Test with:
    python inference_streaming.py --input assets/videos/1.mp4 --output_dir outputs/
"""

import os
from itertools import islice

import ffmpeg
import numpy as np
import torch
import tqdm

import videoseal
from videoseal.evals.metrics import bit_accuracy
from videoseal.models import Videoseal


def embed_video_clip(
    model: Videoseal, clip: np.ndarray, msgs: torch.Tensor
) -> np.ndarray:
    clip_tensor = torch.tensor(clip, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    outputs = model.embed(
        clip_tensor, msgs=msgs, is_video=True, lowres_attenuation=True
    )
    processed_clip = outputs["imgs_w"]
    processed_clip = (processed_clip * 255.0).byte().permute(0, 2, 3, 1).numpy()
    return processed_clip


def embed_interpolated_video_chunks(model, frames, key_frames, msgs, chunk_size):
    """Interpolate between consecutive key frame patterns across streaming chunks."""
    interpolation = {"mode": "bilinear", "align_corners": False, "antialias": True}
    step_size = model.step_size

    def key_patterns():
        for frame in key_frames:
            with torch.no_grad():
                anchor = (
                    torch.tensor(frame[None], dtype=torch.float32).permute(0, 3, 1, 2)
                    / 255.0
                )
                resized = model._resize_video_frames(anchor, interpolation)
                pattern = model._predict_video_watermark(resized, msgs)
            yield pattern

    patterns = key_patterns()
    current = next(patterns, None)
    if current is None:
        return
    following = next(patterns, None)
    phase = 0
    while batch := list(islice(frames, min(chunk_size, step_size - phase))):
        with torch.no_grad():
            clip = (
                torch.tensor(np.stack(batch), dtype=torch.float32).permute(0, 3, 1, 2)
                / 255.0
            )
            resized = model._resize_video_frames(clip, interpolation)
            if following is None:
                blended_patterns = current.expand(len(batch), -1, -1, -1)
            else:
                # Match the model's linspace endpoints without allocating the interval.
                positions = torch.arange(
                    phase, phase + len(batch), device=current.device
                )
                alpha = (
                    1 - positions.to(torch.get_default_dtype()) / (step_size - 1)
                ).view(-1, 1, 1, 1)
                blended_patterns = alpha * current + (1 - alpha) * following
            marked = model._blend_video_watermark(
                clip, resized, blended_patterns, interpolation, lowres_attenuation=True
            )
            if model.clamp:
                marked = marked.clamp(0, 1)
            encoded = (marked * 255.0).byte().permute(0, 2, 3, 1).numpy()
        yield encoded

        phase += len(batch)
        if phase == step_size:
            phase = 0
            if following is not None:
                current = following
                following = next(patterns, None)


def embed_video_chunks(model, frames, msgs, chunk_size, key_frames=None):
    """Yield chunks with key frames aligned to the video start.

    A continuation carries one reference frame. With a chunk size of one,
    this means passing two frames to the model while still reading one at a time.
    """
    step_size = model.step_size
    if chunk_size < 1 or step_size < 1:
        raise ValueError("Chunk size and watermark step size must be positive")

    frames = iter(frames)
    if model.video_mode == "interpolate" and step_size > 1:
        if key_frames is None:
            raise ValueError("Interpolation requires a lookahead source for key frames")
        yield from embed_interpolated_video_chunks(
            model, frames, key_frames, msgs, chunk_size
        )
        return

    batch_size = chunk_size // step_size * step_size
    if batch_size:
        while batch := list(islice(frames, batch_size)):
            yield embed_video_clip(model, np.stack(batch), msgs)
        return

    # An interval can span several batches. Carry its first frame forward so
    # the model uses the same watermark pattern until the next key frame.
    processed = 0
    anchor = None
    while True:
        phase = processed % step_size
        # Reserve room for the reference frame on continuation batches.
        capacity = max(1, chunk_size - 1) if phase else chunk_size
        batch = list(islice(frames, min(capacity, step_size - phase)))
        if not batch:
            return
        if phase == 0:
            anchor = batch[0]
        model_input = np.stack(([anchor] if phase else []) + batch)
        try:
            # Bound the model's internal propagation tensor as well as its input.
            model.step_size = len(model_input)
            marked = embed_video_clip(model, model_input, msgs)
        finally:
            model.step_size = step_size
        yield marked[1:] if phase else marked
        processed += len(batch)


def embed_video(
    model: Videoseal, input_path: str, output_path: str, chunk_size: int, crf: int = 23
) -> None:
    # Read video dimensions
    probe = ffmpeg.probe(input_path)
    video_info = next(
        stream for stream in probe["streams"] if stream["codec_type"] == "video"
    )
    width = int(video_info["width"])
    height = int(video_info["height"])
    fps = float(video_info["r_frame_rate"].split("/")[0]) / float(
        video_info["r_frame_rate"].split("/")[1]
    )
    num_frames = int(video_info["nb_frames"])

    # Open the input video
    decoder = ffmpeg.input(input_path).output(
        "pipe:",
        format="rawvideo",
        pix_fmt="rgb24",
        s="{}x{}".format(width, height),
        r=fps,
    )
    process1 = decoder.run_async(pipe_stdout=True, pipe_stderr=False)
    # Open the output video with optimal thread usage.
    process2 = (
        ffmpeg.input(
            "pipe:",
            format="rawvideo",
            pix_fmt="rgb24",
            s="{}x{}".format(width, height),
            r=fps,
        )
        .output(output_path, vcodec="libx264", pix_fmt="yuv420p", crf=crf, r=fps)
        .overwrite_output()
        .run_async(pipe_stdin=True, pipe_stderr=False)
    )

    # Create a random message
    msgs = model.get_random_msg()
    with open(output_path.replace(".mp4", ".txt"), "w") as f:
        f.write("".join([str(msg.item()) for msg in msgs[0]]))

    frame_size = width * height * 3

    def read_frames(process):
        for raw in iter(lambda: process.stdout.read(frame_size), b""):
            yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)

    # An independent decoder lets us read the next key frame without
    # buffering all intervening full-resolution frames.
    lookahead = None
    lookahead_status = 0
    try:
        key_frames = None
        if model.video_mode == "interpolate" and model.step_size > 1:
            lookahead = decoder.run_async(pipe_stdout=True, pipe_stderr=False)
            key_frames = (
                frame
                for index, frame in enumerate(read_frames(lookahead))
                if index % model.step_size == 0
            )
        frames = tqdm.tqdm(
            read_frames(process1), total=num_frames, desc="Watermark embedding"
        )
        for batch in embed_video_chunks(model, frames, msgs, chunk_size, key_frames):
            process2.stdin.write(batch.tobytes())
    finally:
        process1.stdout.close()
        process2.stdin.close()
        if lookahead is not None:
            lookahead.stdout.close()
            lookahead_status = lookahead.wait()
        decoder_status = process1.wait()
        encoder_status = process2.wait()
    if decoder_status or lookahead_status or encoder_status:
        raise RuntimeError("FFmpeg failed while embedding the watermark")

    return msgs


def detect_video_clip(model: Videoseal, clip: np.ndarray) -> torch.Tensor:
    clip_tensor = torch.tensor(clip, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    outputs = model.detect(clip_tensor, is_video=True)
    output_bits = outputs["preds"][
        :, 1:
    ]  # exclude the first which may be used for detection
    return output_bits


def detect_video(model: Videoseal, input_path: str, chunk_size: int) -> None:
    # Read video dimensions
    probe = ffmpeg.probe(input_path)
    video_info = next(
        stream for stream in probe["streams"] if stream["codec_type"] == "video"
    )
    width = int(video_info["width"])
    height = int(video_info["height"])
    num_frames = int(video_info["nb_frames"])

    # Open the input video
    process1 = (
        ffmpeg.input(input_path)
        .output("pipe:", format="rawvideo", pix_fmt="rgb24")
        .run_async(pipe_stdout=True, pipe_stderr=False)
    )

    # Process the video
    frame_size = width * height * 3
    chunk = np.zeros((chunk_size, height, width, 3), dtype=np.uint8)
    frame_count = 0
    soft_msgs = []
    pbar = tqdm.tqdm(total=num_frames, desc="Watermark extraction")
    while True:
        in_bytes = process1.stdout.read(frame_size)
        if not in_bytes:
            break
        frame = np.frombuffer(in_bytes, np.uint8).reshape([height, width, 3])
        chunk[frame_count % chunk_size] = frame
        frame_count += 1
        pbar.update(1)
        if frame_count % chunk_size == 0:
            soft_msgs.append(detect_video_clip(model, chunk))
    process1.stdout.close()
    process1.wait()

    soft_msgs = torch.cat(soft_msgs, dim=0)
    soft_msgs = soft_msgs.mean(dim=0)  # Average the predictions across all frames
    return soft_msgs


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    video_model = videoseal.load("videoseal")
    step_size = getattr(args, "step_size", None)
    if step_size is not None:
        video_model.step_size = step_size
    video_mode = getattr(args, "video_mode", None)
    if video_mode is not None:
        video_model.video_mode = video_mode
    video_model.eval()
    video_model.to(device)
    video_model.compile()

    # Create the output directory and path
    os.makedirs(args.output_dir, exist_ok=True)
    args.output = os.path.join(args.output_dir, os.path.basename(args.input))

    # Embed the video
    msgs_ori = embed_video(video_model, args.input, args.output, 16)
    print(f"Saved watermarked video to {args.output}")

    # Detect the watermark in the video
    soft_msgs = detect_video(video_model, args.output, 16)
    bit_acc = bit_accuracy(soft_msgs, msgs_ori).item() * 100
    print(f"Binary message extracted with {bit_acc:.1f}% bit accuracy")

    if args.do_audio:
        # Placeholder to do audio watermarking as well
        pass
    else:
        # Copy just the audio from the original video
        temp_output = args.output + ".tmp"
        os.rename(args.output, temp_output)

        audiostream = ffmpeg.input(args.input)
        videostream = ffmpeg.input(temp_output)
        process3 = (
            ffmpeg.output(
                videostream.video,
                audiostream.audio,
                args.output,
                vcodec="copy",
                acodec="copy",
            )
            .overwrite_output()
            .run_async(pipe_stderr=False)
        )
        process3.wait()
        os.remove(temp_output)
        print("Copied audio from the original video")


if __name__ == "__main__":

    import argparse

    import videoseal.utils as utils

    parser = argparse.ArgumentParser(description="Process a video with Video Seal")
    parser.add_argument("--input", type=str, help="Input video path")
    parser.add_argument(
        "--output_dir", type=str, help="Output directory", default="outputs"
    )
    parser.add_argument("--do_audio", type=utils.bool_inst, default=False)
    parser.add_argument(
        "--step-size",
        type=int,
        help="Frame interval between watermark key frames (default: model setting)",
    )
    parser.add_argument(
        "--video-mode",
        choices=("repeat", "alternate", "interpolate"),
        help="Watermark propagation mode (default: model setting)",
    )
    args = parser.parse_args()
    if args.step_size is not None and args.step_size < 1:
        parser.error("--step-size must be positive")

    main(args)
