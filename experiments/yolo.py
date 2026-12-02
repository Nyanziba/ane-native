# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.7.0", "torchvision==0.22.0", "coremltools==9.0", "numpy==2.2.6",
#                 "ultralytics==8.3.150"]
# ///
"""YOLO11n detection head output on the ANE vs Core ML and PyTorch (no NMS; NMS stays on CPU)."""

import sys

import torch
from torch import nn
from ultralytics import YOLO

import harness

IMAGE_SIZE = 640


class RawDetections(nn.Module):
    """Return the [1, 84, 1, anchors] prediction tensor; ane-native needs rank-4 planar I/O."""

    def __init__(self, detection_model):
        super().__init__()
        self.model = detection_model

    def forward(self, image):
        predictions = self.model(image)
        predictions = predictions[0] if isinstance(predictions, (list, tuple)) else predictions
        return predictions.unsqueeze(2)


def main():
    weights = sys.argv[1] if len(sys.argv) > 1 else "yolo11n.pt"
    detection_model = YOLO(str(harness.MODELS.parent / weights)).model.float().eval()
    for module in detection_model.modules():
        if hasattr(module, "export"):
            module.export = True  # trace-friendly Detect head output
    image = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    harness.compare(weights.removesuffix(".pt"), RawDetections(detection_model), {"image": image},
                    ["detections"], iterations=30)


if __name__ == "__main__":
    main()
