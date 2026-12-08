"""Fine-tune a DCSM scorer to choose holding vs. not-holding prompts per image."""

import csv
import re
from pathlib import Path
import os
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLIP_MODEL_NAME = "openai/clip-vit-base-patch16"
IMAGE_SEQUENCE_LENGTH = 197
TEXT_SEQUENCE_LENGTH = 30
HIDDEN_DIMENSION = 128

# Keep this order aligned with the embeddings stored in dcsm_coco_ckpt.pt.
BASE_SPECIAL_WORDS = (
    "above",
    "below",
    "left",
    "right",
    "small",
    "big",
    "not",
    "no",
    "without",
    "but",
    "absent",
)
SPECIAL_WORDS = BASE_SPECIAL_WORDS + ("holding",)
HOLDING_PROMPT = "a hand holding an object"
NOT_HOLDING_PROMPT = "a hand not holding an object"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.training_util_holding import make_and_return_holding_train_data
from src.util.models_and_dataloaders import CrossModalConvNetwork


def load_pretrained_scorer(checkpoint_path, device, dropout_prob):
    """Load the COCO DCSM scorer and append a fixed FR for ``holding``."""
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"DCSM initialization checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    scorer = CrossModalConvNetwork(
        img_seq=IMAGE_SEQUENCE_LENGTH,
        text_seq=TEXT_SEQUENCE_LENGTH,
        hidden_dim=HIDDEN_DIMENSION,
        dropout_prob=dropout_prob,
    ).to(device)
    scorer.load_state_dict(checkpoint["model_state_dict"])

    saved_embeddings = checkpoint.get("external_logic_token_embeddings")
    if isinstance(saved_embeddings, nn.Embedding):
        saved_weights = saved_embeddings.weight.detach().cpu()
    elif torch.is_tensor(saved_embeddings):
        saved_weights = saved_embeddings.detach().cpu()
    else:
        raise ValueError(
            "Checkpoint has no usable external_logic_token_embeddings table."
        )

    expected_shape = (len(BASE_SPECIAL_WORDS), IMAGE_SEQUENCE_LENGTH)
    if tuple(saved_weights.shape) != expected_shape:
        raise ValueError(
            "Unexpected checkpoint FR table shape: "
            f"{tuple(saved_weights.shape)}; expected {expected_shape}."
        )

    functional_rows = nn.Embedding(len(SPECIAL_WORDS), IMAGE_SEQUENCE_LENGTH)
    with torch.no_grad():
        functional_rows.weight[: len(BASE_SPECIAL_WORDS)].copy_(saved_weights)
        # Match the fixed-row initialization used by the original DCSM training.
        new_row = torch.randn(1, IMAGE_SEQUENCE_LENGTH)
        new_row = (F.normalize(new_row, p=2, dim=1) + 1) / 3
        functional_rows.weight[len(BASE_SPECIAL_WORDS)].copy_(new_row[0])
    functional_rows = functional_rows.to(device)
    functional_rows.weight.requires_grad_(False)

    del checkpoint, saved_embeddings, saved_weights
    scorer.train()
    return scorer, functional_rows


def apply_functional_rows(cosine_maps, texts, offset_mapping, functional_rows):
    """Replace each special word's actual CLIP token row with its fixed FR.

    Offset mappings account for CLIP's start token and any BPE-split words.
    Every token piece belonging to a configured functional word receives the
    same row, without changing the map's 197-by-30 dimensions.
    """
    for text_index, text in enumerate(texts):
        offsets = offset_mapping[text_index].tolist()
        lowered_text = text.lower()
        for word_index, word in enumerate(SPECIAL_WORDS):
            for match in re.finditer(rf"\b{re.escape(word)}\b", lowered_text):
                token_positions = [
                    token_index
                    for token_index, (start, end) in enumerate(offsets)
                    if end > start and start < match.end() and end > match.start()
                ]
                if not token_positions:
                    raise ValueError(
                        f"Could not align functional word {word!r} in prompt {text!r}."
                    )
                for token_position in token_positions:
                    cosine_maps[:, text_index, :, token_position] = (
                        functional_rows.weight[word_index]
                        .unsqueeze(0)
                        .expand(cosine_maps.shape[0], -1)
                    )
    return cosine_maps


@torch.no_grad()
def build_dcsm_maps(images, texts, model, image_processor, tokenizer, functional_rows, device):
    """Build standardized image-by-text DCSM grids using the frozen CLIP model."""
    vision_inputs = image_processor(images=images, return_tensors="pt").to(device)
    vision_outputs = model.vision_model(**vision_inputs)
    image_features = model.visual_projection(
        model.vision_model.post_layernorm(vision_outputs.last_hidden_state)
    )
    image_features = F.normalize(image_features, p=2, dim=-1)

    tokenized = tokenizer(
        text=texts,
        padding="max_length",
        max_length=TEXT_SEQUENCE_LENGTH,
        truncation=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offset_mapping = tokenized["offset_mapping"]
    text_inputs = {
        key: tokenized[key].to(device)
        for key in ("input_ids", "attention_mask")
        if key in tokenized
    }
    text_outputs = model.text_model(**text_inputs)
    text_features = model.text_projection(text_outputs.last_hidden_state)
    text_features = F.normalize(text_features, p=2, dim=-1)

    # Images x prompts x image patches x text tokens.
    cosine_maps = torch.einsum("bie,tje->btij", image_features, text_features)
    cosine_maps = apply_functional_rows(
        cosine_maps, texts, offset_mapping, functional_rows
    )
    standard_deviation = cosine_maps.std()
    if not torch.isfinite(standard_deviation) or standard_deviation == 0:
        raise ValueError("Cannot standardize a constant or non-finite DCSM batch.")
    return (cosine_maps - cosine_maps.mean()) / standard_deviation


def two_prompt_loss(scores, targets, criterion):
    """Train each image to prefer its correct prompt over the other prompt."""
    loss = criterion(scores, targets)
    accuracy = (scores.argmax(dim=1) == targets).float().mean()
    return loss, accuracy


def run_epoch(
    data_loader,
    model,
    image_processor,
    tokenizer,
    score_network,
    functional_rows,
    device,
    optimizer=None,
):
    """Run one epoch using two-prompt classification for each image."""
    training = optimizer is not None
    score_network.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    example_count = 0
    group_correct = {
        "holding": 0,
        "not_holding_object_visible": 0,
        "not_holding_hand_only": 0,
    }
    group_count = {group: 0 for group in group_correct}

    for examples in data_loader:
        images = [example["image"] for example in examples]
        targets = torch.tensor(
            [example["target"] for example in examples],
            dtype=torch.long,
            device=device,
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        maps = build_dcsm_maps(
            images,
            [HOLDING_PROMPT, NOT_HOLDING_PROMPT],
            model,
            image_processor,
            tokenizer,
            functional_rows,
            device,
        )
        with torch.set_grad_enabled(training):
            scores = score_network(maps).squeeze(-1)
            loss, _ = two_prompt_loss(scores, targets, criterion)
            if training:
                loss.backward()
        if training:
            optimizer.step()

        predictions = scores.argmax(dim=1)
        batch_correct = predictions == targets
        total_loss += float(loss.detach().cpu()) * len(examples)
        correct += int(batch_correct.sum().item())
        example_count += len(examples)

        for index, example in enumerate(examples):
            if example["label"] == "holding":
                group = "holding"
            elif example["object_visible"]:
                group = "not_holding_object_visible"
            else:
                group = "not_holding_hand_only"
            group_count[group] += 1
            group_correct[group] += int(batch_correct[index].item())

    if example_count == 0:
        raise ValueError("The dataloader produced no annotated images.")

    return {
        "loss": total_loss / example_count,
        "accuracy": correct / example_count,
        "group_accuracy": {
            group: (
                group_correct[group] / group_count[group]
                if group_count[group]
                else None
            )
            for group in group_count
        },
        "group_count": group_count,
    }


def cpu_embedding_copy(functional_rows):
    saved_rows = nn.Embedding(len(SPECIAL_WORDS), IMAGE_SEQUENCE_LENGTH)
    saved_rows.load_state_dict(
        {key: value.detach().cpu() for key, value in functional_rows.state_dict().items()}
    )
    saved_rows.weight.requires_grad_(False)
    return saved_rows


def save_checkpoint(
    path,
    epoch,
    score_network,
    functional_rows,
    optimizer,
    train_loss,
    train_accuracy,
    validation_loss=None,
    validation_accuracy=None,
    best_validation_loss=float("inf"),
):
    path = Path(path)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    saved_embeddings = cpu_embedding_copy(functional_rows)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": {
            key: value.detach().cpu() for key, value in score_network.state_dict().items()
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "external_logic_token_embeddings": saved_embeddings,
        "special_words": list(SPECIAL_WORDS),
        "clip_model_name": CLIP_MODEL_NAME,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "best_validation_loss": best_validation_loss,
    }
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def run_training_holding(
    manifest_path,
    init_checkpoint=None,
    output_dir=None,
    validation_manifest=None,
    epochs=30,
    batch_size=8,
    learning_rate=1e-4,
    dropout_prob=0.001,
    num_workers=0,
    seed=15,
    device="cuda",
):
    """Fine-tune the DCSM scorer using the holding annotation manifest."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(device)

    torch.manual_seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if init_checkpoint is None:
        init_checkpoint = PROJECT_ROOT / "pretrained_models" / "dcsm_coco_ckpt.pt"
    init_checkpoint = Path(init_checkpoint).expanduser().resolve()
    if output_dir is None:
        output_dir = PROJECT_ROOT / "models" / "holding"
    output_dir = Path(output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader = make_and_return_holding_train_data(
        manifest_path,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
    )
    validation_loader = None
    if validation_manifest is not None:
        validation_loader = make_and_return_holding_train_data(
            validation_manifest,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
        )

    score_network, functional_rows = load_pretrained_scorer(
        init_checkpoint, device, dropout_prob
    )

    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).eval().to(device)
    for parameter in clip_model.parameters():
        parameter.requires_grad_(False)
    image_processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL_NAME)
    tokenizer = CLIPTokenizerFast.from_pretrained(CLIP_MODEL_NAME)

    optimizer = torch.optim.Adam(score_network.parameters(), lr=learning_rate)
    history_path = output_dir / "training_history.csv"
    best_validation_loss = float("inf")

    print(f"Training images per epoch: {len(train_loader.dataset)}")
    print(f"Initializing from COCO DCSM checkpoint: {init_checkpoint}")
    print(f"Saving checkpoints under: {output_dir}")

    with history_path.open("w", newline="", encoding="utf-8") as history_file:
        history_writer = csv.DictWriter(
            history_file,
            fieldnames=(
                "epoch",
                "train_loss",
                "train_accuracy",
                "train_holding_accuracy",
                "train_not_holding_object_visible_accuracy",
                "train_not_holding_hand_only_accuracy",
                "validation_loss",
                "validation_accuracy",
                "validation_holding_accuracy",
                "validation_not_holding_object_visible_accuracy",
                "validation_not_holding_hand_only_accuracy",
            ),
        )
        history_writer.writeheader()

        for epoch in range(1, epochs + 1):
            train_stats = run_epoch(
                train_loader,
                clip_model,
                image_processor,
                tokenizer,
                score_network,
                functional_rows,
                device,
                optimizer=optimizer,
            )

            validation_stats = None
            if validation_loader is not None:
                validation_stats = run_epoch(
                    validation_loader,
                    clip_model,
                    image_processor,
                    tokenizer,
                    score_network,
                    functional_rows,
                    device,
                )

            history_writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_stats["loss"],
                    "train_accuracy": train_stats["accuracy"],
                    "train_holding_accuracy": train_stats["group_accuracy"]["holding"],
                    "train_not_holding_object_visible_accuracy": train_stats[
                        "group_accuracy"
                    ]["not_holding_object_visible"],
                    "train_not_holding_hand_only_accuracy": train_stats[
                        "group_accuracy"
                    ]["not_holding_hand_only"],
                    "validation_loss": "" if validation_stats is None else validation_stats["loss"],
                    "validation_accuracy": (
                        "" if validation_stats is None else validation_stats["accuracy"]
                    ),
                    "validation_holding_accuracy": (
                        ""
                        if validation_stats is None
                        else validation_stats["group_accuracy"]["holding"]
                    ),
                    "validation_not_holding_object_visible_accuracy": (
                        ""
                        if validation_stats is None
                        else validation_stats["group_accuracy"][
                            "not_holding_object_visible"
                        ]
                    ),
                    "validation_not_holding_hand_only_accuracy": (
                        ""
                        if validation_stats is None
                        else validation_stats["group_accuracy"][
                            "not_holding_hand_only"
                        ]
                    ),
                }
            )
            history_file.flush()

            print(
                f"Epoch {epoch}/{epochs}: train loss={train_stats['loss']:.4f}, "
                f"train accuracy={train_stats['accuracy']:.4f}"
                + (
                    ""
                    if validation_stats is None
                    else f", validation loss={validation_stats['loss']:.4f}, "
                    f"validation accuracy={validation_stats['accuracy']:.4f}"
                )
            )

            is_best_validation = (
                validation_stats is not None
                and validation_stats["loss"] < best_validation_loss
            )
            if is_best_validation:
                assert validation_stats is not None
                best_validation_loss = validation_stats["loss"]

            save_checkpoint(
                output_dir / "last.pt",
                epoch,
                score_network,
                functional_rows,
                optimizer,
                train_stats["loss"],
                train_stats["accuracy"],
                None if validation_stats is None else validation_stats["loss"],
                None if validation_stats is None else validation_stats["accuracy"],
                best_validation_loss,
            )
            if is_best_validation:
                assert validation_stats is not None
                save_checkpoint(
                    output_dir / "best.pt",
                    epoch,
                    score_network,
                    functional_rows,
                    optimizer,
                    train_stats["loss"],
                    train_stats["accuracy"],
                    validation_stats["loss"],
                    validation_stats["accuracy"],
                    best_validation_loss,
                )

    print(f"Training history saved to {history_path}")
    return output_dir / "last.pt"
