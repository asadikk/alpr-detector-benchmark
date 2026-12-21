import json
import shutil
import zipfile
from pathlib import Path

import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from torchvision.transforms import functional as F


def download(repo: str, raw_dir: Path, splits: list[str]) -> None:
    for split in splits:
        target = raw_dir / split
        if (target / "_annotations.coco.json").exists():
            continue
        archive = hf_hub_download(repo, f"data/{split}.zip", repo_type="dataset", local_dir=raw_dir / "zips")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)


def coco_path(raw_dir: Path, split: str) -> Path:
    return raw_dir / split / "_annotations.coco.json"


def coco_to_yolo(raw_dir: Path, yolo_dir: Path, splits: list[str]) -> Path:
    for split in splits:
        coco = json.loads(coco_path(raw_dir, split).read_text())
        img_out = yolo_dir / "images" / split
        lbl_out = yolo_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        boxes: dict[int, list] = {}
        for ann in coco["annotations"]:
            boxes.setdefault(ann["image_id"], []).append(ann["bbox"])

        for img in coco["images"]:
            src = raw_dir / split / img["file_name"]
            dst = img_out / img["file_name"]
            if not dst.exists():
                shutil.copy(src, dst)

            w, h = img["width"], img["height"]
            lines = []
            for x, y, bw, bh in boxes.get(img["id"], []):
                lines.append(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
            (lbl_out / f"{Path(img['file_name']).stem}.txt").write_text("\n".join(lines))

    yaml_path = yolo_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {yolo_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/valid\n"
        "test: images/test\n"
        "names:\n  0: license_plate\n"
    )
    return yaml_path


class PlateDataset(torch.utils.data.Dataset):
    def __init__(self, raw_dir: Path, split: str, train: bool = False):
        self.root = raw_dir / split
        coco = json.loads(coco_path(raw_dir, split).read_text())
        self.images = coco["images"]
        self.boxes: dict[int, list] = {}
        for ann in coco["annotations"]:
            if ann["bbox"][2] > 1 and ann["bbox"][3] > 1:
                self.boxes.setdefault(ann["image_id"], []).append(ann["bbox"])
        self.train = train

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        info = self.images[idx]
        image = F.to_tensor(Image.open(self.root / info["file_name"]).convert("RGB"))
        xywh = torch.tensor(self.boxes.get(info["id"], []), dtype=torch.float32).reshape(-1, 4)
        boxes = torch.cat([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]], dim=1)

        if self.train and torch.rand(1).item() < 0.5:
            image = image.flip(-1)
            width = image.shape[-1]
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]

        target = {
            "boxes": boxes,
            "labels": torch.ones(len(boxes), dtype=torch.int64),
            "image_id": info["id"],
        }
        return image, target


def collate(batch):
    return tuple(zip(*batch))
