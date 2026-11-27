"""Export NBDetect checkpoints to Core ML models that take the camera image directly.

Differences from export_coreml.py:
- Input is an image (Core ML converts BGRA pixel buffers to RGB and scales to [0, 1]).
- ImageNet normalization runs inside the model, so the app can't get it wrong.
- Input geometry matches training: frames were 1280x720 and resized on the short side,
  so the "512" model sees 910x512, not a stretched 512x512 square.
- Output is a single probability, "p_biting" (softmax over [not_biting, biting], index 1).

Usage: python export_coreml_image.py --sizes 224 384 512 --out coreml_image
       python export_coreml_image.py --checkpoint runs/exp01/best_model.pt --sizes 224
"""
import argparse
import pathlib

import coremltools as ct
import numpy as np
import torch
from torch import nn

from nbdetect.model import LABEL_TO_INDEX, build_model

TRAIN_FRAME = (1280, 720)  # width, height of the captured training frames


class Deployable(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: RGB in [0, 1]
        logits = self.model((x - self.mean) / self.std)
        return torch.softmax(logits, dim=1)[:, LABEL_TO_INDEX["biting"]]


def geometry(short_side: int) -> tuple:
    """(height, width) produced by torchvision Resize(short_side) on a TRAIN_FRAME image."""
    w, h = TRAIN_FRAME
    return short_side, int(short_side * w / h)


def export(size: int, out_dir: pathlib.Path, checkpoint: pathlib.Path = None) -> pathlib.Path:
    model = build_model(num_classes=2, pretrained=False)
    # Checkpoints pickle their training args (PosixPath); allow only that type.
    with torch.serialization.safe_globals([pathlib.PosixPath]):
        state = torch.load(checkpoint or f"checkpoint/nbdetect_mobilenetv3_{size}.pt", map_location="cpu")
    model.load_state_dict(state.get("model_state_dict", state))
    wrapped = Deployable(model).eval()

    h, w = geometry(size)
    example = torch.rand(1, 3, h, w)
    traced = torch.jit.trace(wrapped, example)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=example.shape, scale=1 / 255.0, color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="p_biting")],
        minimum_deployment_target=ct.target.macOS13,
    )
    mlmodel.short_description = f"NBDetect MobileNetV3 nail-biting classifier, {w}x{h} RGB input"
    mlmodel.user_defined_metadata["output"] = "p_biting = P(biting)"
    mlmodel.user_defined_metadata["input_geometry"] = f"{w}x{h} (16:9, aspect-fill crop of the camera frame)"
    path = out_dir / f"NailBiteClassifier_{size}.mlpackage"
    mlmodel.save(str(path))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[224, 384, 512])
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("coreml_image"))
    parser.add_argument("--checkpoint", type=pathlib.Path, help="Export this checkpoint (with one --sizes value).")
    args = parser.parse_args()
    if args.checkpoint and len(args.sizes) != 1:
        parser.error("--checkpoint needs exactly one --sizes value")
    args.out.mkdir(parents=True, exist_ok=True)
    for s in args.sizes:
        print("saved", export(s, args.out, args.checkpoint), "input", geometry(s)[::-1])
