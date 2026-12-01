# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Export the watermark detector of a Video Seal model card to ONNX, and check
that ONNX Runtime gives the same predictions as PyTorch.

Only the detector network is exported. Resizing to 256x256 is done outside
the graph, so the ONNX model takes:
    imgs:  float32, shape (B, 3, 256, 256), RGB values in [0, 1]
and returns:
    preds: float32, shape (B, 1 + nbits)
           preds[:, 0]  -> detection logit
           preds[:, 1:] -> message bit logits (bit = 1 if logit > 0)

Usage:
    python scripts/export_onnx.py --model_card videoseal --output videoseal_detector.onnx
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

import videoseal


def export_detector(model, output: str, opset: int) -> None:
    detector = model.detector.eval()
    dummy = torch.rand(1, 3, model.img_size, model.img_size)
    torch.onnx.export(
        detector,
        (dummy,),
        output,
        input_names=["imgs"],
        output_names=["preds"],
        dynamic_axes={"imgs": {0: "batch"}, "preds": {0: "batch"}},
        opset_version=opset,
        external_data=False,  # single self-contained .onnx file
    )
    print(f"Exported detector to {output}")


@torch.no_grad()
def verify(model, output: str, image: str) -> None:
    import onnxruntime as ort

    # watermark a real image with PyTorch
    img = Image.open(image).convert("RGB").resize((512, 512))
    imgs = TF.to_tensor(img).unsqueeze(0)
    out = model.embed(imgs, is_video=False)
    imgs_w, msgs = out["imgs_w"], out["msgs"]

    # same preprocessing as Videoseal.detect: resize to 256x256, keep [0, 1]
    x = F.interpolate(imgs_w, size=(model.img_size, model.img_size),
                      mode="bilinear", align_corners=False, antialias=True)

    preds_pt = model.detector(x).numpy()
    session = ort.InferenceSession(output, providers=["CPUExecutionProvider"])
    preds_onnx = session.run(None, {"imgs": x.numpy()})[0]

    msgs = msgs.numpy().astype(bool)
    bit_acc_pt = ((preds_pt[:, 1:] > 0) == msgs).mean()
    bit_acc_onnx = ((preds_onnx[:, 1:] > 0) == msgs).mean()
    print(f"max abs diff (ONNX vs PyTorch): {np.abs(preds_onnx - preds_pt).max():.2e}")
    print(f"bit accuracy  PyTorch: {bit_acc_pt:.4f} | ONNX: {bit_acc_onnx:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_card", default="videoseal",
                        help="model card name, e.g. videoseal, pixelseal, chunkyseal")
    parser.add_argument("--output", default="videoseal_detector.onnx")
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--image", default="assets/imgs/1.jpg",
                        help="image used to check ONNX against PyTorch")
    parser.add_argument("--skip_verify", action="store_true")
    args = parser.parse_args()

    model = videoseal.load(args.model_card).eval()
    export_detector(model, args.output, args.opset)
    if not args.skip_verify:
        verify(model, args.output, args.image)


if __name__ == "__main__":
    main()
