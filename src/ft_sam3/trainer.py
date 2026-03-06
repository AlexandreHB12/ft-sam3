"""Main training loop for embedding-based SAM3 decoder fine-tuning."""

from __future__ import annotations

import logging
import time
from importlib import import_module
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config
from .dataset_embeddings import PanopTILsEmbeddingDataset, embedding_collate_fn
from .losses import Sam3FineTuningLoss
from .models import Sam3ForFineTuning
from .transformers_compat import Sam3VisionEncoderOutput

logger = logging.getLogger(__name__)


def _build_dataloaders(cfg: Config) -> tuple[DataLoader, DataLoader | None]:
    """Create embedding-based train and validation loaders."""
    import json

    embeddings_dir = cfg.data.panoptils_embeddings_dir
    if embeddings_dir is None:
        raise ValueError("panoptils_embeddings_dir must be set for training")
    if not Path(embeddings_dir).exists():
        raise FileNotFoundError(f"Embeddings directory does not exist: {embeddings_dir}")

    logger.info("Using precomputed embeddings from %s", embeddings_dir)

    def make_dataset(stems: list[str]) -> PanopTILsEmbeddingDataset:
        return PanopTILsEmbeddingDataset(
            image_stems=stems,
            embeddings_dir=embeddings_dir,
            masks_dir=cfg.data.panoptils_masks_dir,
            csv_dir=cfg.data.panoptils_csv_dir,
            exclude_blood=cfg.data.panoptils_exclude_blood,
            max_instances=cfg.data.panoptils_max_instances,
            min_nucleus_area=cfg.data.panoptils_min_nucleus_area,
        )

    train_stems = json.loads(Path(cfg.data.panoptils_train_stems).read_text())
    if cfg.data.max_train_samples is not None:
        train_stems = train_stems[: cfg.data.max_train_samples]
    train_ds = make_dataset(train_stems)
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        collate_fn=embedding_collate_fn,
        drop_last=True,
    )

    val_dl = None
    val_stems_path = Path(cfg.data.panoptils_val_stems)
    if val_stems_path.exists():
        val_stems = json.loads(val_stems_path.read_text())
        if cfg.data.max_val_samples is not None:
            val_stems = val_stems[: cfg.data.max_val_samples]
        val_ds = make_dataset(val_stems)
        val_dl = DataLoader(
            val_ds,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            num_workers=cfg.data.num_workers,
            pin_memory=cfg.data.pin_memory,
            collate_fn=embedding_collate_fn,
        )

    logger.info("Train samples: %d", len(train_ds))
    if val_dl is not None:
        logger.info("Val samples: %d", len(val_ds))

    return train_dl, val_dl


def _prepare_batch(batch: dict, processor, device: torch.device) -> dict:
    """Move an embedding batch to the target device."""
    common = {
        "gt_masks":    batch["masks"].to(device),
        "gt_boxes":    batch["boxes"].to(device),
        "gt_class_ids": batch["class_ids"].to(device),
        "valid_mask":  batch["valid_mask"].to(device),
    }

    fpn_hs = tuple(t.to(device) for t in batch["fpn_hidden_states"])
    fpn_pe = tuple(t.to(device) for t in batch["fpn_position_encoding"])
    vision_embeds = Sam3VisionEncoderOutput(
        fpn_hidden_states=fpn_hs,
        fpn_position_encoding=fpn_pe,
    )
    return {"vision_embeds": vision_embeds, **common}


# ======================================================================
# Train one epoch
# ======================================================================

def _autocast(device: torch.device, cfg: Config):
    """Return an autocast context appropriate for the current device."""
    amp_dtype = getattr(torch, cfg.train.amp_dtype, torch.bfloat16)
    if cfg.train.use_amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    if cfg.train.use_amp and device.type == "mps":
        return torch.autocast(device_type="mps", dtype=torch.float16)
    import contextlib
    return contextlib.nullcontext()

def _train_one_epoch(
    model: Sam3ForFineTuning,
    criterion: Sam3FineTuningLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    train_dl: DataLoader,
    device: torch.device,
    scaler: torch.GradScaler | None,
    cfg: Config,
    epoch: int,
) -> dict[str, float]:
    model.train()
    accum_steps = cfg.train.gradient_accumulation_steps
    log_every = cfg.train.log_every_n_steps

    running_losses: dict[str, float] = {}
    step_count = 0

    for step, batch in enumerate(train_dl):
        prepared = _prepare_batch(batch, None, device)

        with _autocast(device, cfg):
            outputs = model(prepared["vision_embeds"])
            loss_dict = criterion(
                pred_logits=outputs["pred_logits"],
                pred_boxes=outputs["pred_boxes"],
                pred_masks=outputs["pred_masks"],
                gt_boxes=prepared["gt_boxes"],
                gt_masks=prepared["gt_masks"],
                gt_class_ids=prepared["gt_class_ids"],
                valid_mask=prepared["valid_mask"],
            )
            loss = loss_dict["loss_total"] / accum_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % accum_steps == 0:
            if cfg.train.max_grad_norm > 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()
            step_count += 1

        # Accumulate logging
        for k, v in loss_dict.items():
            running_losses[k] = running_losses.get(k, 0.0) + v.item()

        if (step + 1) % log_every == 0:
            avg = {k: v / log_every for k, v in running_losses.items()}
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                "Epoch %d | Step %d/%d | loss=%.4f | lr=%.2e",
                epoch,
                step + 1,
                len(train_dl),
                avg.get("loss_total", 0),
                lr,
            )
            running_losses = {}

    return {k: v / max(step_count, 1) for k, v in running_losses.items()}


# ======================================================================
# Validation
# ======================================================================

@torch.no_grad()
def _validate(
    model: Sam3ForFineTuning,
    criterion: Sam3FineTuningLoss,
    val_dl: DataLoader,
    device: torch.device,
    cfg: Config,
) -> dict[str, float]:
    model.eval()
    total_losses: dict[str, float] = {}
    n_batches = 0

    for batch in val_dl:
        prepared = _prepare_batch(batch, None, device)
        with _autocast(device, cfg):
            outputs = model(prepared["vision_embeds"])
            loss_dict = criterion(
                pred_logits=outputs["pred_logits"],
                pred_boxes=outputs["pred_boxes"],
                pred_masks=outputs["pred_masks"],
                gt_boxes=prepared["gt_boxes"],
                gt_masks=prepared["gt_masks"],
                gt_class_ids=prepared["gt_class_ids"],
                valid_mask=prepared["valid_mask"],
            )
        for k, v in loss_dict.items():
            total_losses[k] = total_losses.get(k, 0.0) + v.item()
        n_batches += 1

    avg = {k: v / max(n_batches, 1) for k, v in total_losses.items()}
    logger.info("Validation | loss=%.4f", avg.get("loss_total", 0))
    return avg


# ======================================================================
# Public entry point
# ======================================================================

def train(cfg: Config) -> None:
    """Run the full training procedure."""
    torch.manual_seed(cfg.train.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info("Using device: %s", device)

    # Model & criterion
    model = Sam3ForFineTuning(cfg).to(device)
    criterion = Sam3FineTuningLoss(cfg).to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.get_param_groups(),
        weight_decay=cfg.train.weight_decay,
    )

    # Data (build once)
    train_dl, val_dl = _build_dataloaders(cfg)

    # Scheduler (linear warmup + cosine decay)
    total_steps = (
        len(train_dl)
        // cfg.train.gradient_accumulation_steps
        * cfg.train.num_epochs
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.train.learning_rate,
        total_steps=max(total_steps, 1),
        pct_start=min(cfg.train.warmup_steps / max(total_steps, 1), 0.9),
        anneal_strategy="cos",
    )

    # AMP scaler (CUDA only; MPS uses autocast without a GradScaler)
    scaler = (
        torch.GradScaler("cuda")
        if cfg.train.use_amp and device.type == "cuda"
        else None
    )

    # Output directory
    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")

    # Optional W&B
    if cfg.train.wandb_project:
        try:
            wandb = import_module("wandb")
            wandb.init(
                project=cfg.train.wandb_project,
                name=cfg.train.wandb_run_name,
                config=cfg._to_dict(),
            )
        except ModuleNotFoundError:
            logger.warning("wandb not installed – skipping W&B logging")

    # ---- Training loop ----
    best_val_loss = float("inf")
    for epoch in range(1, cfg.train.num_epochs + 1):
        t0 = time.time()
        _train_one_epoch(model, criterion, optimizer, scheduler, train_dl, device, scaler, cfg, epoch)
        elapsed = time.time() - t0
        logger.info("Epoch %d completed in %.1fs", epoch, elapsed)

        # Validation
        if val_dl is not None and epoch % cfg.train.eval_every_n_epochs == 0:
            val_metrics = _validate(model, criterion, val_dl, device, cfg)
            val_loss = val_metrics.get("loss_total", float("inf"))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), out_dir / "best_model.pt")
                logger.info("New best model saved (val_loss=%.4f)", val_loss)

            if cfg.train.wandb_project:
                try:
                    wandb = import_module("wandb")
                    wandb.log({f"val/{k}": v for k, v in val_metrics.items()}, step=epoch)
                except Exception:
                    pass

        # Periodic checkpoint
        if epoch % cfg.train.save_every_n_epochs == 0:
            ckpt_path = out_dir / f"checkpoint_epoch{epoch}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                ckpt_path,
            )
            logger.info("Checkpoint saved: %s", ckpt_path)

    # Final save
    torch.save(model.state_dict(), out_dir / "final_model.pt")
    logger.info("Training complete. Final model saved to %s", out_dir / "final_model.pt")
