from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


EMOTIONS = ("Neutral", "Angry", "Happy", "Surprise", "Sad", "Fear")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

CK_LABEL_MAP = {
    "anger": "Angry",
    "fear": "Fear",
    "happy": "Happy",
    "neutral": "Neutral",
    "sadness": "Sad",
    "surprise": "Surprise",
}

JAFFE_LABEL_MAP = {
    "Angry": "Angry",
    "Fear": "Fear",
    "Happy": "Happy",
    "Neutral": "Neutral",
    "Sad": "Sad",
    "Surprise": "Surprise",
}

CK_CANONICAL_SPLIT_NAMES = {name.lower(): name for name in ("train", "test")}


@dataclass(frozen=True)
class DatasetRecord:
    image: np.ndarray
    label: str
    path: Path
    split: str
    subject_id: str | None = None


class DatasetValidationError(ValueError):
    pass


def validate_dataset(dataset_root: str | Path) -> dict:
    root = Path(dataset_root)
    name = root.name.upper()
    if name not in {"CK", "JAFFE"}:
        raise DatasetValidationError(f"Unsupported dataset name '{root.name}'. Use a folder named CK or JAFFE.")
    if not root.is_dir():
        raise DatasetValidationError(f"Dataset directory not found: {root}")

    expected = {"train", "test"}
    actual = {p.name.lower() for p in root.iterdir() if p.is_dir()}
    missing_splits = expected - actual
    if missing_splits:
        raise DatasetValidationError(f"{name} missing split folders: {sorted(missing_splits)}")

    label_map = CK_LABEL_MAP if name == "CK" else JAFFE_LABEL_MAP
    summary = {"name": name, "root": str(root), "splits": {}, "missing_classes": [], "unreadable": []}
    for split in ("train", "test"):
        split_root = next(p for p in root.iterdir() if p.is_dir() and p.name.lower() == split)
        split_summary = {"class_counts": {}, "image_count": 0}
        folders = {p.name.lower() if name == "CK" else p.name: p for p in split_root.iterdir() if p.is_dir()}
        for source_name in label_map:
            key = source_name.lower() if name == "CK" else source_name
            folder = folders.get(key)
            canonical = label_map[source_name]
            if folder is None:
                split_summary["class_counts"][canonical] = 0
                summary["missing_classes"].append({"split": split, "class": canonical})
                continue
            files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
            split_summary["class_counts"][canonical] = len(files)
            split_summary["image_count"] += len(files)
            for path in files:
                if cv2.imread(str(path), cv2.IMREAD_UNCHANGED) is None:
                    summary["unreadable"].append(str(path))
        summary["splits"][split] = split_summary
    return summary


def load_dataset(dataset_root: str | Path) -> tuple[list[np.ndarray], list[str], list[Path], list[str]]:
    root = Path(dataset_root)
    name = root.name.upper()
    if name not in {"CK", "JAFFE"}:
        raise DatasetValidationError(f"Unsupported dataset name '{root.name}'. Use CK or JAFFE.")
    summary = validate_dataset(root)
    if summary["unreadable"]:
        raise DatasetValidationError(f"Unreadable images found: {summary['unreadable']}")
    if summary["missing_classes"]:
        raise DatasetValidationError(f"Missing required class folders: {summary['missing_classes']}")
    label_map = CK_LABEL_MAP if name == "CK" else JAFFE_LABEL_MAP
    images: list[np.ndarray] = []
    labels: list[str] = []
    paths: list[Path] = []
    splits: list[str] = []

    for split_dir in ("train", "test"):
        split_root = root / split_dir
        if not split_root.exists():
            continue
        for label_dir in sorted(split_dir_path for split_dir_path in split_root.iterdir() if split_dir_path.is_dir()):
            mapped = label_map.get(label_dir.name.lower() if name == "CK" else label_dir.name)
            if mapped is None:
                continue
            for path in sorted(label_dir.iterdir()):
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}:
                    continue
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    continue
                images.append(cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA))
                labels.append(mapped)
                paths.append(path)
                splits.append(split_dir)

    if not images:
        raise ValueError(f"No readable images found in {root}")
    return images, labels, paths, splits


def subject_id_from_jaffe(path: Path) -> str:
    return path.name.split(".", 1)[0][:2]


def extract_subject_ids(paths: Iterable[Path], dataset_name: str) -> list[str | None]:
    name = dataset_name.upper()
    if name == "JAFFE":
        return [subject_id_from_jaffe(path) for path in paths]
    return [None for _ in paths]


def find_cross_split_exact_duplicates(records: Iterable[DatasetRecord]) -> list[tuple[str, str]]:
    import hashlib

    by_hash: dict[str, Path] = {}
    duplicates: list[tuple[str, str]] = []
    seen_splits: dict[str, str] = {}
    for record in records:
        digest = hashlib.sha256(record.path.read_bytes()).hexdigest()
        if digest in by_hash:
            previous = by_hash[digest]
            previous_split = seen_splits[digest]
            if previous_split != record.split:
                duplicates.append((str(previous), str(record.path)))
        else:
            by_hash[digest] = record.path
            seen_splits[digest] = record.split
    return duplicates
