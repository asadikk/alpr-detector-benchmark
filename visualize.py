import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from platedet import MODELS, LABELS, slug
from platedet import viz


def load_history(runs_dir: Path, key: str) -> pd.DataFrame | None:
    if key == "fasterrcnn":
        path = runs_dir / key / "log.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path)
        return df.rename(columns={"val_map50_95": "map"})[["epoch", "map"]]

    path = runs_dir / key / "results.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df.rename(columns={"metrics/mAP50-95(B)": "map"})[["epoch", "map"]]


def pick_images(reads: dict[str, pd.DataFrame], n: int, seed: int) -> list[str]:
    common = set.intersection(*(set(r.file_name) for r in reads.values()))
    rich = sorted(f for f in common if any((r[r.file_name == f].text.str.len() >= 6).any() for r in reads.values()))
    random.Random(seed).shuffle(rich)
    return rich[:n]


def main() -> None:
    parser = argparse.ArgumentParser(description="Make figures and the demo GIF.")
    parser.add_argument("--frames", type=int, default=16, help="Number of test images in the GIF")
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    root = Path(__file__).parent
    results = root / "results"
    figures = root / "assets" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    image_dir = root / "data" / "raw" / "test"
    viz.style()

    det = pd.read_csv(results / "detection.csv")
    keys = [k for k in MODELS if k in set(det.key)]
    labels = {k: LABELS[k] for k in keys}

    viz.workflow(root / "assets" / "workflow.png")
    viz.pr_curves(json.loads((results / "pr_curves.json").read_text()), labels, figures / "pr_curves.png")
    viz.tradeoff(det, figures / "speed_accuracy.png")

    histories = {k: h for k in keys if (h := load_history(root / "runs", k)) is not None}
    viz.training_curves(histories, labels, figures / "training_curves.png")

    ocr_path = results / "ocr.csv"

    if not ocr_path.exists():
        print("no OCR results yet, skipping OCR figures and GIF")
        return

    ocr = pd.read_csv(ocr_path)
    viz.ocr_bars(ocr, {LABELS[k]: k for k in keys}, figures / "ocr.png")

    reads = {k: pd.read_csv(results / f"ocr_{slug(LABELS[k])}.csv", dtype={"text": str}).fillna("") for k in keys}
    files = pick_images(reads, args.frames, args.seed)

    frames = []
    for f in files:
        image = cv2.imread(str(image_dir / f))
        panels = [viz.draw(image, reads[k][reads[k].file_name == f], viz.COLORS[k], LABELS[k]) for k in keys]
        frames.append(viz.side_by_side(panels))

    width = max(fr.shape[1] for fr in frames)
    height = max(fr.shape[0] for fr in frames)
    canvas = [cv2.copyMakeBorder(fr, 0, height - fr.shape[0], 0, width - fr.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
              for fr in frames]

    cv2.imwrite(str(figures / "qualitative.png"), np.vstack(canvas[:4]))
    rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in canvas]
    imageio.mimsave(root / "assets" / "demo.gif", rgb, duration=1400, loop=0)
    print(f"wrote {len(rgb)} frames to assets/demo.gif")


if __name__ == "__main__":
    main()
