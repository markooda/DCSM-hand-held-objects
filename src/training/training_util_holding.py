"""Data loading helpers for the binary holding/not-holding DCSM task."""

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset


HOLDING_CAPTION = "a hand holding an object"
NOT_HOLDING_CAPTION = "a hand not holding an object"


def load_manifest_records(manifest_path):
    """Load usable crop records from the annotator's CSV manifest.

    Paths in the manifest are resolved relative to the manifest file. Rows
    labelled ``skip`` are omitted. For not-holding rows, ``object_visible``
    separates hard negatives (hand and object visible) from hand-only examples.
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Annotation manifest not found: {manifest_path}")

    required_columns = {"source_image", "crop_image", "label", "object_visible"}
    records = {"holding": [], "not_holding_object_visible": [], "not_holding_hand_only": []}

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
                continue
            if label not in {"holding", "not_holding"}:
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

            record = {
                "source_image": (row.get("source_image") or "").strip(),
                "crop_image": crop_path,
                "label": label,
            }
            if label == "holding":
                records["holding"].append(record)
                continue

            object_visible = (row.get("object_visible") or "").strip().lower()
            if object_visible in {"true", "yes", "1"}:
                records["not_holding_object_visible"].append(record)
            elif object_visible in {"false", "no", "0"}:
                records["not_holding_hand_only"].append(record)
            else:
                raise ValueError(
                    "not_holding rows need object_visible set to true or false; "
                    f"invalid value {object_visible!r} on line {line_number}."
                )

    if not records["holding"]:
        raise ValueError("The manifest has no usable holding examples.")
    if not records["not_holding_object_visible"] and not records["not_holding_hand_only"]:
        raise ValueError("The manifest has no usable not_holding examples.")

    return records


def _open_rgb(path: Path):
    with Image.open(path) as image:
        return image.convert("RGB")


class HoldingPairDataset(Dataset):
    """Yield balanced holding/non-holding image-caption pairs.

    Each item contains two versions of the same matched pair. Version 0 puts
    the holding example first; version 1 reverses the order. The returned
    dictionaries match the keys consumed by the existing DCSM training loop.
    """

    def __init__(self, manifest_path):
        self.records = load_manifest_records(manifest_path)
        self.holding = self.records["holding"]
        self.negative_groups = [
            group
            for group in (
                self.records["not_holding_object_visible"],
                self.records["not_holding_hand_only"],
            )
            if group
        ]
        self.not_holding_count = sum(len(group) for group in self.negative_groups)

        # Alternate available negative subtypes. If both are present, this
        # samples object-visible and hand-only negatives evenly per epoch.
        if len(self.negative_groups) > 1:
            balanced_negative_length = len(self.negative_groups) * max(
                len(group) for group in self.negative_groups
            )
        else:
            balanced_negative_length = self.not_holding_count
        self.pair_count = max(len(self.holding), balanced_negative_length)

    def __len__(self):
        return self.pair_count

    def _negative_for_index(self, index):
        group_index = index % len(self.negative_groups)
        group = self.negative_groups[group_index]
        item_index = (index // len(self.negative_groups)) % len(group)
        return group[item_index]

    def __getitem__(self, index):
        holding_record = self.holding[index % len(self.holding)]
        not_holding_record = self._negative_for_index(index)
        holding_image = _open_rgb(holding_record["crop_image"])
        not_holding_image = _open_rgb(not_holding_record["crop_image"])

        holding_pair = {
            "image_options": holding_image,
            "caption_options": HOLDING_CAPTION,
            "opposite_image_options": not_holding_image,
            "opposite_caption_options": NOT_HOLDING_CAPTION,
        }
        not_holding_pair = {
            "image_options": not_holding_image.copy(),
            "caption_options": NOT_HOLDING_CAPTION,
            "opposite_image_options": holding_image.copy(),
            "opposite_caption_options": HOLDING_CAPTION,
        }
        return holding_pair, not_holding_pair


def collate_holding_pairs(batch):
    """Wrap one task group in the same batch structure used by train.py."""
    return {"dataset_0": batch}


def make_and_return_holding_train_data(
    manifest_path,
    batch_size=8,
    num_workers=0,
    shuffle=True,
):
    """Create the holding-task dataloader from an annotations.csv manifest."""
    dataset = HoldingPairDataset(manifest_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_holding_pairs,
    )


def standardize(tensor):
    """Z-score normalize DCSM maps, matching the original training utility."""
    return (tensor - tensor.mean()) / tensor.std()
