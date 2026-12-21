import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as F
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .data import PlateDataset, collate


def build(imgsz: int = 640, pretrained: bool = True):
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights="DEFAULT" if pretrained else None,
        # Without this, torchvision fetches ImageNet backbone weights even when loading our own checkpoint.
        weights_backbone=None if not pretrained else "DEFAULT",
        min_size=imgsz,
        max_size=imgsz,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model


def load(weights: Path, imgsz: int, device: str):
    model = build(imgsz, pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def detect(model, paths: list[Path], device: str) -> list[tuple[np.ndarray, np.ndarray]]:
    images = [F.to_tensor(Image.open(p).convert("RGB")).to(device) for p in paths]
    out = model(images)
    return [(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy()) for o in out]


def train(raw_dir: Path, out_dir: Path, imgsz: int, epochs: int, batch: int, lr: float,
          momentum: float, weight_decay: float, device: str, workers: int, seed: int,
          fraction: float = 1.0) -> Path:
    from .metrics import coco_eval

    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_set = PlateDataset(raw_dir, "train", train=True)
    if fraction < 1.0:
        keep = torch.randperm(len(train_set))[: int(len(train_set) * fraction)].tolist()
        train_set = torch.utils.data.Subset(train_set, keep)
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch, shuffle=True, num_workers=workers,
        collate_fn=collate, persistent_workers=workers > 0,
    )

    model = build(imgsz).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)

    total = epochs * len(loader)
    warmup = min(500, len(loader))
    schedule = lambda step: (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * step / total))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

    best_map, best_path = -1.0, out_dir / "best.pt"
    log = out_dir / "log.csv"
    log.write_text("epoch,loss,val_map50,val_map50_95,seconds\n")

    for epoch in range(1, epochs + 1):
        model.train()
        start, running = time.time(), 0.0
        for i, (images, targets) in enumerate(loader):
            images = [img.to(device) for img in images]
            targets = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets]

            losses = model(images, targets)
            loss = sum(losses.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            running += loss.item()
            if i % 100 == 0:
                print(f"epoch {epoch} [{i}/{len(loader)}] loss {loss.item():.4f}")

        model.eval()
        stats = coco_eval(raw_dir, "valid", lambda paths: detect(model, paths, device))
        elapsed = time.time() - start
        mean_loss = running / len(loader)
        print(f"epoch {epoch} loss {mean_loss:.4f} mAP50 {stats['map50']:.4f} mAP50-95 {stats['map']:.4f} ({elapsed:.0f}s)")
        with log.open("a") as f:
            f.write(f"{epoch},{mean_loss:.5f},{stats['map50']:.5f},{stats['map']:.5f},{elapsed:.1f}\n")

        torch.save(model.state_dict(), out_dir / "last.pt")
        if stats["map"] > best_map:
            best_map = stats["map"]
            torch.save(model.state_dict(), best_path)

    return best_path
