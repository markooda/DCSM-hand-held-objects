"""Command-line entry point for holding/not-holding DCSM training."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_holding import run_training_holding


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a DCSM scorer for hand-held-object prompts."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to annotations.csv produced by the image labeler.",
    )
    parser.add_argument(
        "--validation-manifest",
        type=Path,
        help="Optional separate validation manifest.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "pretrained_models" / "dcsm_coco_ckpt.pt",
        help="DCSM checkpoint used to initialize the scorer and existing FRs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "holding",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")

    run_training_holding(
        manifest_path=args.manifest,
        validation_manifest=args.validation_manifest,
        init_checkpoint=args.init_checkpoint,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout_prob=args.dropout,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
