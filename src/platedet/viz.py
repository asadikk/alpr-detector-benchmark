from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

COLORS = {"yolov8": "#257de0", "fasterrcnn": "#f47230", "rtdetr": "#00b894"}
MARKERS = {"yolov8": "o", "fasterrcnn": "s", "rtdetr": "D"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def pr_curves(curves: dict[str, list[float]], labels: dict[str, str], out: Path) -> None:
    recall = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for key, prec in curves.items():
        prec = np.array(prec)
        valid = prec >= 0
        ax.plot(recall[valid], prec[valid], color=COLORS[key], lw=2, label=labels[key])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left")
    fig.savefig(out)
    plt.close(fig)


def tradeoff(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for _, r in df.iterrows():
        ax.scatter(r.latency_ms, r["map"], s=40 + r.params_m * 6, color=COLORS[r.key], marker=MARKERS[r.key],
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{r.model}\n{r.params_m:.1f}M params", (r.latency_ms, r["map"]), textcoords="offset points",
                    xytext=(8, -4), fontsize=7.5, color=INK)
    ax.set_xlabel("Latency per image (ms, batch 1)")
    ax.set_ylabel("mAP@[.5:.95]")
    ax.set_xlim(0, df.latency_ms.max() * 1.6)
    lo, hi = df["map"].min(), df["map"].max()
    ax.set_ylim(lo - 0.05, hi + 0.04)
    fig.savefig(out)
    plt.close(fig)


def training_curves(histories: dict[str, pd.DataFrame], labels: dict[str, str], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for key, h in histories.items():
        ax.plot(h.epoch, h["map"], color=COLORS[key], lw=2, marker=MARKERS[key], ms=4, label=labels[key])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation mAP@[.5:.95]")
    ax.legend(loc="lower right")
    fig.savefig(out)
    plt.close(fig)


def ocr_bars(df: pd.DataFrame, keys: dict[str, str], out: Path) -> None:
    metrics = [("read_rate", "Read rate (all detections)")]
    if "cer" in df:
        metrics = [("cer", "CER on labelled subset (lower is better)"), ("exact_match", "Exact plate match")] + metrics

    fig, axes = plt.subplots(1, len(metrics), figsize=(2.4 * len(metrics), 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(df))
    for ax, (col, title) in zip(axes, metrics):
        colors = [COLORS.get(keys.get(s, ""), "#9c9c9c") for s in df.source]
        ax.barh(y, df[col], color=colors, height=0.6, edgecolor="white", linewidth=2)
        for yi, v in zip(y, df[col]):
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=7.5, color=INK)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlim(0, max(1.0, df[col].max() * 1.2))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, df.source)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def draw(image: np.ndarray, reads: pd.DataFrame, color: str, title: str, width: int = 420) -> np.ndarray:
    img = image.copy()
    bgr = tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))
    scale = width / img.shape[1]
    img = cv2.resize(img, (width, int(img.shape[0] * scale)))
    thick = 2
    for _, r in reads.iterrows():
        x1, y1, x2, y2 = (int(v * scale) for v in (r.x1, r.y1, r.x2, r.y2))
        cv2.rectangle(img, (x1, y1), (x2, y2), bgr, thick)
        label = r.text if r.text else "?"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y1 - 4 if y1 - th - 8 > 0 else y2 + th + 4
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 3), bgr, -1)
        cv2.putText(img, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    bar = np.full((28, width, 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.rectangle(bar, (0, 24), (width, 27), bgr, -1)
    return np.vstack([bar, img])


def side_by_side(panels: list[np.ndarray], gap: int = 6) -> np.ndarray:
    h = max(p.shape[0] for p in panels)
    padded = [np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)]) for p in panels]
    spacer = np.full((h, gap, 3), 255, np.uint8)
    out = padded[0]
    for p in padded[1:]:
        out = np.hstack([out, spacer, p])
    return out


def workflow(out: Path) -> None:
    steps = [
        ("Input image", "#f2f2f2"),
        ("Detector\nYOLOv8n /\nFaster R-CNN /\nRT-DETR-L", "#dbe9fb"),
        ("Plate crop\n+5% per side", "#f2f2f2"),
        ("Preprocess\ngrayscale,\nbicubic upscale\nto 128 px", "#f2f2f2"),
        ("EasyOCR\nCRAFT + CRNN", "#d7f3ec"),
        ("Plate text\n+ confidence", "#f2f2f2"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 1.25))
    ax.set_axis_off()
    w, gap = 1.0, 0.28
    for i, (text, fill) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 0.7, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc=fill, ec=MUTED, lw=0.8))
        ax.text(x + w / 2, 0.35, text, ha="center", va="center", fontsize=6, color=INK, linespacing=1.25)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.03, 0.35), xytext=(x + w + 0.03, 0.35),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9))
    ax.set_xlim(-0.05, len(steps) * (w + gap) - gap + 0.05)
    ax.set_ylim(-0.05, 0.75)
    fig.savefig(out)
    plt.close(fig)
