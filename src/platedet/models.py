from pathlib import Path

import numpy as np
import torch

from . import frcnn

MODELS = ["yolov8", "fasterrcnn", "rtdetr"]

LABELS = {
    "yolov8": "YOLOv8n",
    "fasterrcnn": "Faster R-CNN",
    "rtdetr": "RT-DETR-L",
}


def slug(label: str) -> str:
    return label.lower().replace(" ", "_").replace("-", "")


def weights_path(runs_dir: Path, name: str) -> Path:
    if name == "fasterrcnn":
        return runs_dir / name / "best.pt"
    return runs_dir / name / "weights" / "best.pt"


class Detector:
    def __init__(self, name: str, weights: Path, imgsz: int, device: str, conf: float = 0.001):
        self.name = name
        self.imgsz = imgsz
        self.device = device
        self.conf = conf

        if name == "fasterrcnn":
            self.model = frcnn.load(weights, imgsz, device)
            self.model.roi_heads.score_thresh = conf
        elif name == "rtdetr":
            from ultralytics import RTDETR
            self.model = RTDETR(str(weights))
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(weights))

    def __call__(self, paths: list[Path]) -> list[tuple[np.ndarray, np.ndarray]]:
        if self.name == "fasterrcnn":
            return frcnn.detect(self.model, paths, self.device)

        results = self.model.predict(
            [str(p) for p in paths], imgsz=self.imgsz, conf=self.conf,
            device=self.device, max_det=100, verbose=False,
        )
        return [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in results]

    def num_params(self) -> int:
        net = self.model if self.name == "fasterrcnn" else self.model.model
        return sum(p.numel() for p in net.parameters())

    @torch.no_grad()
    def warmup(self, path: Path, n: int = 3) -> None:
        for _ in range(n):
            self([path])
