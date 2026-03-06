"""Training and model configuration for SAM3 fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    """Dataset paths and loading settings."""

    panoptils_rgbs_dir: str = "data/panoptils_raw/rgbs"
    panoptils_masks_dir: str = "data/panoptils_raw/masks"
    panoptils_csv_dir: str = "data/panoptils_raw/csv"
    panoptils_train_stems: str = "data/panoptils_raw/train_stems.json"
    panoptils_val_stems: str = "data/panoptils_raw/val_stems.json"
    panoptils_exclude_blood: bool = True
    panoptils_max_instances: int = 200
    panoptils_min_nucleus_area: int = 8

    # --- Precomputed embeddings (optional) ---
    # Directory containing one <stem>.pt per image, produced by
    # `python main.py precompute`.  When set and the directory exists,
    # training skips the frozen vision encoder entirely.
    panoptils_embeddings_dir: str | None = None

    num_workers: int = 4
    pin_memory: bool = True
    # Limit dataset size (None = use all); useful for smoke-testing
    max_train_samples: int | None = None
    max_val_samples: int | None = None


@dataclass
class VocabularyConfig:
    """Domain-specific class names used to build the text prompt."""

    class_names: list[str] = field(default_factory=lambda: ["object"])

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


@dataclass
class FreezeConfig:
    """Controls which encoder components remain frozen."""

    freeze_vision_encoder: bool = True
    freeze_text_encoder: bool = True


@dataclass
class TrainConfig:
    """Training hyper-parameters."""

    # Basics
    pretrained_model: str = "facebook/sam3"
    output_dir: str = "outputs"
    seed: int = 42

    # Optimiser
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    max_grad_norm: float = 1.0

    # Schedule
    num_epochs: int = 50
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    eval_every_n_epochs: int = 5
    save_every_n_epochs: int = 10

    # Loss weights
    loss_mask_weight: float = 5.0
    loss_dice_weight: float = 5.0
    loss_box_weight: float = 5.0
    loss_giou_weight: float = 2.0
    loss_class_weight: float = 2.0

    # Mixed precision
    use_amp: bool = True
    amp_dtype: str = "bfloat16"  # "float16" or "bfloat16"

    # Logging
    log_every_n_steps: int = 10
    wandb_project: str | None = None
    wandb_run_name: str | None = None


@dataclass
class Config:
    """Top-level configuration aggregating all sub-configs."""

    data: DataConfig = field(default_factory=DataConfig)
    vocab: VocabularyConfig = field(default_factory=VocabularyConfig)
    freeze: FreezeConfig = field(default_factory=FreezeConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def save(self, path: str | Path) -> None:
        """Persist config as JSON."""
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """Load config from a JSON file."""
        import json

        raw = json.loads(Path(path).read_text())
        return cls(
            data=DataConfig(**raw.get("data", {})),
            vocab=VocabularyConfig(**raw.get("vocab", {})),
            freeze=FreezeConfig(**raw.get("freeze", {})),
            train=TrainConfig(**raw.get("train", {})),
        )

    # -- helpers ----------------------------------------------------------

    def _to_dict(self) -> dict:
        from dataclasses import asdict

        return asdict(self)
