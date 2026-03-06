"""CLI entry point for embedding-first SAM3 fine-tuning.

Supported workflow:
    1. Precompute encoder embeddings on GPU.
    2. Fine-tune the decoder from those embeddings.
"""

from __future__ import annotations

import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ft-sam3")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute SAM3 embeddings and fine-tune the decoder")
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- train ----
    train_p = sub.add_parser("train", help="Run training")
    train_p.add_argument("--config", type=str, default=None, help="Path to config JSON")
    train_p.add_argument("--vocab", type=str, nargs="+", default=None, help="Vocabulary class names")
    train_p.add_argument("--data-dir", type=str, default=None, help="PanopTILs data dir (sets rgb/mask/stem paths)")
    train_p.add_argument("--epochs", type=int, default=None)
    train_p.add_argument("--batch-size", type=int, default=None)
    train_p.add_argument("--lr", type=float, default=None)
    train_p.add_argument("--output-dir", type=str, default=None)
    train_p.add_argument("--max-samples", type=int, default=None,
                         help="Limit train+val to N images each (smoke-test mode)")
    train_p.add_argument("--embeddings-dir", type=str, default=None,
                         help="Directory of precomputed vision embeddings")

    # ---- precompute ----
    pre_p = sub.add_parser("precompute", help="Precompute vision embeddings on GPU")
    pre_p.add_argument("--config", type=str, default=None, help="Path to config JSON")
    pre_p.add_argument("--embeddings-dir", type=str, required=True,
                       help="Output directory for <stem>.pt embedding files")
    pre_p.add_argument("--split", type=str, default="all", choices=["train", "val", "all"],
                       help="Which split to process (default: all)")

    return parser.parse_args()


def _build_config(args: argparse.Namespace):
    from src.ft_sam3.config import Config, VocabularyConfig

    if args.config is not None:
        cfg = Config.load(args.config)
    else:
        cfg = Config()

    # CLI overrides
    if hasattr(args, "vocab") and args.vocab is not None:
        cfg.vocab = VocabularyConfig(class_names=args.vocab)
    if hasattr(args, "data_dir") and args.data_dir:
        from pathlib import Path
        d = Path(args.data_dir)
        cfg.data.panoptils_rgbs_dir = str(d / "rgbs")
        cfg.data.panoptils_masks_dir = str(d / "masks")
        cfg.data.panoptils_csv_dir = str(d / "csv")
        cfg.data.panoptils_train_stems = str(d / "train_stems.json")
        cfg.data.panoptils_val_stems = str(d / "val_stems.json")
    if hasattr(args, "epochs") and args.epochs is not None:
        cfg.train.num_epochs = args.epochs
    if hasattr(args, "batch_size") and args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if hasattr(args, "lr") and args.lr is not None:
        cfg.train.learning_rate = args.lr
    if hasattr(args, "output_dir") and args.output_dir:
        cfg.train.output_dir = args.output_dir
    if hasattr(args, "max_samples") and args.max_samples is not None:
        cfg.data.max_train_samples = args.max_samples
        cfg.data.max_val_samples = args.max_samples
    if hasattr(args, "embeddings_dir") and args.embeddings_dir is not None:
        cfg.data.panoptils_embeddings_dir = args.embeddings_dir

    return cfg


def cmd_precompute(args: argparse.Namespace) -> None:
    from pathlib import Path

    from src.ft_sam3.precompute import precompute

    cfg = _build_config(args)
    output_dir = Path(args.embeddings_dir)
    logger.info(
        "Precomputing %s embeddings -> %s", args.split, output_dir
    )
    precompute(cfg, output_dir, split=args.split)


def cmd_train(args: argparse.Namespace) -> None:
    from src.ft_sam3.trainer import train

    cfg = _build_config(args)
    logger.info("Starting training with vocabulary: %s", cfg.vocab.class_names)
    train(cfg)


def main() -> None:
    args = _parse_args()
    commands = {
        "precompute": cmd_precompute,
        "train": cmd_train,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
