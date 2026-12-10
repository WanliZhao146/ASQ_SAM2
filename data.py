from __future__ import annotations

import json
from pathlib import Path

LABELS = ("face_mask", "eyebrow_pattern", "eye_pattern", "forehead_pattern", "nose_pattern", "mouth_pattern")

def label_from_mask_name(image_id: str, name: str) -> str:
    remainder = name[len(image_id) + 1:]
    for label in sorted(LABELS, key=len, reverse=True):
        if remainder == f"{label}_00.png" or remainder.startswith(f"{label}_"):
            return label
    raise ValueError(f"Cannot parse label from {name}")

def accepted_images(root: Path, split: str, split_root: Path | None = None) -> list[dict]:
    records = []
    data = root / "data" if (root / "data/images").is_dir() else root
    if split_root is None:
        images = [(path, split) for path in sorted((data / "images" / split).glob("*"))]
    else:
        selected = json.loads((split_root / f"{split}.json").read_text(encoding="utf-8"))
        images = [(data / rec["image"], rec["split"]) for rec in selected]
    for image_path, source_split in images:
        annotation_path = data / "annotations" / f"{image_path.stem}.json"
        if not annotation_path.exists(): raise FileNotFoundError(annotation_path)
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        if annotation.get("annotation_status") != "accepted": continue
        masks = [{"path": p, "label": label_from_mask_name(image_path.stem, p.name)} for p in sorted((data / "masks" / source_split).glob(f"{image_path.stem}_*.png"))]
        if masks: records.append({"image_id": image_path.stem, "image_path": image_path, "masks": masks, "region_status": annotation.get("region_status", {})})
    if not records:
        raise ValueError(f"No accepted images in {split} under {root}")
    return records


SLOTS = (
    "face_mask_00", "eyebrow_pattern_left_00", "eyebrow_pattern_right_00",
    "eye_pattern_left_00", "eye_pattern_right_00", "forehead_pattern_00",
    "nose_pattern_00", "mouth_pattern_00",
)


def slot_for_name(image_id: str, filename: str) -> int:
    stem = Path(filename).stem
    suffix = stem[len(image_id) + 1:]
    return SLOTS.index(suffix)
