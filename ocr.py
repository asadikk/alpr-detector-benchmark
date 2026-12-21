import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

from platedet import MODELS, LABELS, slug
from platedet.data import coco_path
from platedet.metrics import iou_matrix
from platedet.ocr import PlateReader, crop_box, alnum, cer


def load_labels(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, dtype={"text": str}).fillna("")


def gt_boxes(raw_dir: Path, split: str) -> list[dict]:
    coco = json.loads(coco_path(raw_dir, split).read_text())
    names = {img["id"]: img["file_name"] for img in coco["images"]}
    return [
        {"file_name": names[a["image_id"]], "box": [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]], "score": 1.0}
        for a in coco["annotations"]
    ]


def model_boxes(results_dir: Path, raw_dir: Path, split: str, name: str, conf: float) -> list[dict]:
    coco = json.loads(coco_path(raw_dir, split).read_text())
    names = {img["id"]: img["file_name"] for img in coco["images"]}
    preds = json.loads((results_dir / f"preds_{name}.json").read_text())
    return [
        {"file_name": names[p["image_id"]], "box": [p["bbox"][0], p["bbox"][1], p["bbox"][0] + p["bbox"][2], p["bbox"][1] + p["bbox"][3]], "score": p["score"]}
        for p in preds if p["score"] >= conf
    ]


def read_all(reader: PlateReader, boxes: list[dict], image_dir: Path) -> pd.DataFrame:
    rows, cache = [], {}
    for b in boxes:
        if b["file_name"] not in cache:
            cache = {b["file_name"]: cv2.imread(str(image_dir / b["file_name"]))}
        crop = crop_box(cache[b["file_name"]], np.array(b["box"]))
        start = time.perf_counter()
        text, conf = reader.read(crop)
        rows.append({
            "file_name": b["file_name"],
            "x1": b["box"][0], "y1": b["box"][1], "x2": b["box"][2], "y2": b["box"][3],
            "det_score": b["score"],
            "text": text,
            "ocr_conf": conf,
            "ocr_ms": (time.perf_counter() - start) * 1000,
        })
    return pd.DataFrame(rows)


def score_against_labels(reads: pd.DataFrame, labels: pd.DataFrame) -> tuple[float, float]:
    errors, exact = [], []
    for _, lab in labels.iterrows():
        cands = reads[reads.file_name == lab.file_name]
        pred = ""
        if len(cands):
            ious = iou_matrix(np.array([[lab.x1, lab.y1, lab.x2, lab.y2]]), cands[["x1", "y1", "x2", "y2"]].to_numpy())[0]
            if ious.max() >= 0.5:
                pred = cands.iloc[int(ious.argmax())].text
        errors.append(min(cer(pred, lab.text), 1.0))
        exact.append(alnum(pred) == alnum(lab.text))
    return float(np.mean(errors)), float(np.mean(exact))


def summarize(name: str, reads: pd.DataFrame, min_chars: int, labels: pd.DataFrame | None) -> dict:
    n_chars = reads.text.map(lambda t: len(alnum(t)))
    row = {
        "source": name,
        "crops": len(reads),
        "read_rate": float((n_chars >= min_chars).mean()) if len(reads) else 0.0,
        "mean_ocr_conf": float(reads.ocr_conf.mean()) if len(reads) else 0.0,
        "mean_chars": float(n_chars.mean()) if len(reads) else 0.0,
        "ocr_ms": float(reads.ocr_ms.median()) if len(reads) else 0.0,
    }
    if labels is not None:
        row["cer"], row["exact_match"] = score_against_labels(reads, labels)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OCR on detected plates and compare detectors end to end.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--split", default="test")
    parser.add_argument("--gpu", action="store_true", help="Let EasyOCR use the GPU if it supports it")
    args = parser.parse_args()

    root = Path(__file__).parent
    config = yaml.safe_load((root / "config.yaml").read_text())
    ocr_cfg = config["ocr"]
    raw_dir = root / config["data"]["raw_dir"]
    results_dir = root / "results"
    image_dir = raw_dir / args.split
    labels = load_labels(results_dir / "plate_labels.csv")

    reader = PlateReader(ocr_cfg["languages"], ocr_cfg["upscale_height"], ocr_cfg["clahe"],
                         ocr_cfg["pad"], ocr_cfg["gray"], gpu=args.gpu)

    sources = {"Ground truth boxes": gt_boxes(raw_dir, args.split)}
    for name in args.models:
        if (results_dir / f"preds_{name}.json").exists():
            sources[LABELS[name]] = model_boxes(results_dir, raw_dir, args.split, name, config["evaluation"]["conf"])

    rows = []
    for source, boxes in sources.items():
        print(f"reading {len(boxes)} plates from {source}")
        reads = read_all(reader, boxes, image_dir)
        reads.to_csv(results_dir / f"ocr_{slug(source)}.csv", index=False, float_format="%.4f")
        rows.append(summarize(source, reads, ocr_cfg["min_chars"], labels))
        print("  " + "  ".join(f"{k} {v:.3f}" for k, v in rows[-1].items() if isinstance(v, float)))

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "ocr.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
