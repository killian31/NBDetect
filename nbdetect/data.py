import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from .model import LABEL_TO_INDEX


@dataclass(frozen=True)
class Record:
    image_path: Path
    label: str


def load_split_records(dataset_root: Path, split: str) -> List[Record]:
    """Read annotated sessions under dataset_root/<split>."""
    dataset_root = dataset_root.expanduser().resolve()
    split_dir = (dataset_root / split).resolve()
    if not split_dir.exists() or not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory {split_dir} does not exist.")

    records: List[Record] = []
    for session_dir in sorted(split_dir.iterdir()):
        annotations_csv = session_dir / "annotations.csv"
        images_dir = session_dir / "images"
        if not annotations_csv.exists() or not images_dir.exists():
            continue
        # The annotator appends a row on every (re)label, so the last row per frame wins.
        labels = {}
        with annotations_csv.open("r", newline="") as csv_file:
            for row in csv.DictReader(csv_file):
                if row.get("label") in LABEL_TO_INDEX and row.get("filename"):
                    labels[row["filename"]] = row["label"]
        for filename, label in labels.items():
            image_path = images_dir / filename
            if image_path.exists():
                records.append(Record(image_path=image_path, label=label))
    if not records:
        raise RuntimeError(f"No annotated samples found in {split_dir}.")
    return records


def create_transforms(image_size: int = 224, crop_scale: float = 1.0, zoom_out: float = 1.0):
    """crop_scale < 1 adds random zoom/reframing (keeps a crop of at least that share of the
    frame), so the model leans less on how a particular camera frames you."""
    if image_size <= 0:
        raise ValueError("image_size must be positive.")

    normalize = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # Training frames are 16:9 (1280x720); Resize(short side) keeps that, so does the crop.
    size_16x9 = (image_size, int(image_size * 1280 / 720))
    resize = (
        v2.RandomResizedCrop(size_16x9, scale=(crop_scale, 1.0), ratio=(16 / 9 * 0.9, 16 / 9 * 1.1), antialias=True)
        if crop_scale < 1.0
        else v2.Resize(image_size)
    )
    # zoom_out > 1: half the time, shrink the frame onto a canvas up to zoom_out times larger (mean-color fill),
    # so the model also sees people smaller and farther away. The crop above only ever zooms in.
    zoom = [v2.RandomZoomOut(fill=(124, 116, 104), side_range=(1.0, zoom_out), p=0.5)] if zoom_out > 1.0 else []
    train_tf = v2.Compose(
        [
            *zoom,
            resize,
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply(
                [
                    v2.ColorJitter(
                        brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05
                    )
                ],
                p=0.9,
            ),
            v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.2),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            normalize,
        ]
    )
    eval_tf = v2.Compose(
        [
            v2.Resize(image_size, antialias=True),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            normalize,
        ]
    )
    return train_tf, eval_tf


class NailBitingDataset(Dataset):
    def __init__(self, records: Sequence[Record], transform: v2.Compose) -> None:
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record.image_path).convert("RGB")
        tensor = self.transform(image)
        label = torch.tensor(LABEL_TO_INDEX[record.label], dtype=torch.long)
        return tensor, label
