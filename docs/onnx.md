# Exporting the detector to ONNX

This document explains how to export the Video Seal watermark detector to ONNX, so that it can be run outside of PyTorch (e.g. with ONNX Runtime in C++, C#, or in the browser with `onnxruntime-web`).

Only the detector is exported. Embedding still needs the PyTorch model (or the [TorchScript](torchscript.md) one).

## Export

Install the extra dependencies:
```bash
pip install onnx onnxruntime onnxscript
```

Then run:
```bash
python scripts/export_onnx.py --model_card videoseal --output videoseal_detector.onnx
```

The script exports `model.detector` to a single `.onnx` file, then watermarks `assets/imgs/1.jpg` with the PyTorch model and checks that ONNX Runtime and PyTorch decode the same message. You should see something like:
```
max abs diff (ONNX vs PyTorch): 2.28e-04
bit accuracy  PyTorch: 1.0000 | ONNX: 1.0000
```

Options:
- `--model_card`: any card in `videoseal/cards` (`videoseal`, `pixelseal`, `chunkyseal`, ...).
- `--opset`: ONNX opset version (default: 18).
- `--image`: image used for the check.
- `--skip_verify`: only export.

Tested with torch 2.15, onnx 1.23, onnxruntime 1.32. Export with the same (or older) opset that your runtime supports.

## Inputs and outputs

| | Name | Shape | Description |
|---|---|---|---|
| Input | `imgs` | `[B, 3, 256, 256]` float32 | RGB images with values in [0, 1] |
| Output | `preds` | `[B, 1+K]` float32 | Raw logits, K = number of bits (256 for `videoseal`) |

- `preds[:, 0]`: detection bit (not used by the current models).
- `preds[:, 1:]`: one logit per message bit. Positive means bit 1, negative means bit 0.

The batch dimension is dynamic, the spatial size is not.

## Preprocessing

The resize to 256x256 is **not** part of the ONNX graph, you have to do it yourself. `Videoseal.detect` does:
```python
imgs = F.interpolate(imgs, size=(256, 256), mode="bilinear", align_corners=False, antialias=True)
```

If the decoded message looks random, it is almost always one of these:
- pixel values in [0, 255] instead of [0, 1],
- channels in HWC order (e.g. straight from a canvas or OpenCV) instead of CHW,
- BGR instead of RGB,
- applying a sigmoid and then thresholding at 0 instead of 0.5. The outputs are logits, so threshold them at 0.

A different resize method (e.g. without antialiasing) only changes the logits slightly, but it can flip a few bits on heavily compressed images.

## Python example

```python
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

session = ort.InferenceSession("videoseal_detector.onnx", providers=["CPUExecutionProvider"])

img = to_tensor(Image.open("path/to/watermarked.jpg").convert("RGB")).unsqueeze(0)
img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False, antialias=True)

preds = session.run(None, {"imgs": img.numpy()})[0]  # 1 x (1+K)
message = (preds[0, 1:] > 0).astype(np.uint8)
```

## JavaScript example (onnxruntime-web)

```js
import * as ort from "onnxruntime-web";

const session = await ort.InferenceSession.create("videoseal_detector.onnx");

// draw the image at 256x256 and read the pixels
const canvas = new OffscreenCanvas(256, 256);
const ctx = canvas.getContext("2d");
ctx.imageSmoothingQuality = "high";
ctx.drawImage(bitmap, 0, 0, 256, 256);
const { data } = ctx.getImageData(0, 0, 256, 256); // RGBA, HWC, 0-255

// convert to CHW float32 in [0, 1]
const size = 256 * 256;
const input = new Float32Array(3 * size);
for (let i = 0; i < size; i++) {
  input[i] = data[4 * i] / 255;
  input[size + i] = data[4 * i + 1] / 255;
  input[2 * size + i] = data[4 * i + 2] / 255;
}

const { preds } = await session.run({ imgs: new ort.Tensor("float32", input, [1, 3, 256, 256]) });
const message = Array.from(preds.data.slice(1), (x) => (x > 0 ? 1 : 0));
```
