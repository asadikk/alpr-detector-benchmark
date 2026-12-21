import contextlib
import io
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .data import coco_path

DetectFn = Callable[[list[Path]], list[tuple[np.ndarray, np.ndarray]]]


def run_detector(raw_dir: Path, split: str, detect: DetectFn, batch: int = 8) -> tuple[COCO, list[dict]]:
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco_path(raw_dir, split)))

    ids = sorted(gt.getImgIds())
    preds = []
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        paths = [raw_dir / split / gt.imgs[j]["file_name"] for j in chunk]
        for image_id, (boxes, scores) in zip(chunk, detect(paths)):
            for (x1, y1, x2, y2), s in zip(boxes.tolist(), scores.tolist()):
                preds.append({
                    "image_id": image_id,
                    "category_id": 0,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": s,
                })
    return gt, preds


def summarize(gt: COCO, preds: list[dict]) -> tuple[dict, np.ndarray]:
    if not preds:
        return {"map": 0.0, "map50": 0.0, "map75": 0.0, "map_small": 0.0, "map_medium": 0.0, "map_large": 0.0, "ar100": 0.0}, np.zeros(101)

    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(preds)
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    s = ev.stats
    stats = {
        "map": s[0], "map50": s[1], "map75": s[2],
        "map_small": s[3], "map_medium": s[4], "map_large": s[5],
        "ar100": s[8],
    }
    pr_curve = ev.eval["precision"][0, :, 0, 0, 2]
    return stats, pr_curve


def coco_eval(raw_dir: Path, split: str, detect: DetectFn) -> dict:
    gt, preds = run_detector(raw_dir, split, detect)
    return summarize(gt, preds)[0]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def precision_recall(gt: COCO, preds: list[dict], conf: float, iou: float) -> dict:
    tp = fp = 0
    n_gt = len(gt.getAnnIds())
    by_image: dict[int, list] = {}
    for p in preds:
        if p["score"] >= conf:
            by_image.setdefault(p["image_id"], []).append(p)

    for image_id in gt.getImgIds():
        anns = gt.loadAnns(gt.getAnnIds(imgIds=image_id))
        g = np.array([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)]).reshape(-1, 4)
        dets = sorted(by_image.get(image_id, []), key=lambda d: -d["score"])
        used = np.zeros(len(g), dtype=bool)
        for d in dets:
            x, y, w, h = d["bbox"]
            if len(g):
                ious = iou_matrix(np.array([[x, y, x + w, y + h]]), g)[0]
                ious[used] = 0
                j = ious.argmax()
                if ious[j] >= iou:
                    used[j] = True
                    tp += 1
                    continue
            fp += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(n_gt, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"precision": precision, "recall": recall, "f1": f1}


def latency(detect: DetectFn, paths: list[Path], device: str, warmup: int = 10) -> float:
    def sync():
        if device == "mps":
            torch.mps.synchronize()
        elif device.startswith("cuda"):
            torch.cuda.synchronize()

    for p in paths[:warmup]:
        detect([p])
    sync()

    times = []
    for p in paths:
        start = time.perf_counter()
        detect([p])
        sync()
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
