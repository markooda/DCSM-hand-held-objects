"""Per-image data loading helpers for holding/not-holding DCSM training."""

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset


LABEL_TO_TARGET = {"holding": 0, "not_holding": 1}


def load_manifest_records(manifest_path):
    """Load labeled crop records and summarize their holding subtypes."""
    manifest_path = Path(manifest_path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Annotation manifest not found: {manifest_path}")

    required_columns = {"source_image", "crop_image", "label", "object_visible"}
    records = []
    counts = {
        "holding": 0,
        "not_holding": 0,
        "not_holding_object_visible": 0,
        "not_holding_hand_only": 0,
        "skip": 0,
    }

    with manifest_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = required_columns - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{manifest_path} is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        for line_number, row in enumerate(reader, start=2):
            label = (row.get("label") or "").strip().lower()
            if label == "skip":
                counts["skip"] += 1
                continue
            if label not in LABEL_TO_TARGET:
                raise ValueError(
                    f"Invalid label {label!r} on manifest line {line_number}."
                )

            crop_value = (row.get("crop_image") or "").strip()
            if not crop_value:
                raise ValueError(
                    f"Missing crop_image on manifest line {line_number}."
                )
            crop_path = Path(crop_value)
            if not crop_path.is_absolute():
                crop_path = manifest_path.parent / crop_path
            crop_path = crop_path.resolve()
            if not crop_path.is_file():
                raise FileNotFoundError(
                    f"Crop on manifest line {line_number} does not exist: {crop_path}"
                )

            object_visible = None
            if label == "holding":
                counts["holding"] += 1
                object_visible = True
            else:
                visible_value = (row.get("object_visible") or "").strip().lower()
                if visible_value in {"true", "yes", "1"}:
                    object_visible = True
                    counts["not_holding_object_visible"] += 1
                elif visible_value in {"false", "no", "0"}:
                    object_visible = False
                    counts["not_holding_hand_only"] += 1
                else:
                    raise ValueError(
                        "not_holding rows need object_visible set to true or false; "
                        f"invalid value {visible_value!r} on line {line_number}."
                    )
                counts["not_holding"] += 1

            records.append(
                {
                    "source_image": (row.get("source_image") or "").strip(),
                    "crop_image": crop_path,
                    "label": label,
                    "target": LABEL_TO_TARGET[label],
                    "object_visible": object_visible,
                }
            )

    if not counts["holding"]:
        raise ValueError("The manifest has no usable holding examples.")
    if not counts["not_holding"]:
        raise ValueError("The manifest has no usable not_holding examples.")

    return records, counts


class HoldingImageDataset(Dataset):
    """Return one crop, its binary target, and object-visibility metadata."""

    def __init__(self, manifest_path):
        self.records, self.counts = load_manifest_records(manifest_path)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["crop_image"]) as opened_image:
            image = opened_image.convert("RGB")
        return {
            "image": image,
            "target": record["target"],
            "label": record["label"],
            "object_visible": record["object_visible"],
            "source_image": record["source_image"],
        }


def collate_holding_images(batch):
    """Keep PIL images and their labels together as a list of records."""
    return batch


def make_and_return_holding_train_data(
    manifest_path,
    batch_size=8,
    num_workers=0,
    shuffle=True,
):
    """Create a loader of individual images, labels, and subtype metadata."""
    dataset = HoldingImageDataset(manifest_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_holding_images,
    )


def standardize(tensor):
    """Z-score normalize DCSM maps, matching the original training utility."""
    return (tensor - tensor.mean()) / tensor.std()
