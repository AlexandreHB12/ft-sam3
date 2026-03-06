"""Precompute SAM3 vision encoder embeddings for all PanopTILs images.

Run this on a GPU machine to generate one ``<stem>.pt`` file per image.
Training can then load these files directly and skip the frozen vision encoder
entirely, reducing per-step cost from ~10 s to under 1 s on MPS, and from
~1 s to ~0.1 s on a modern GPU.

The saved ``.pt`` file is a plain dict::

    {
        "fpn_hidden_states":    tuple[torch.FloatTensor, ...],  # [C_i, H_i, W_i] each
        "fpn_position_encoding": tuple[torch.FloatTensor, ...],  # same shapes
    }

These correspond 1-to-1 to ``Sam3VisionEncoderOutput.fpn_hidden_states`` and
``fpn_position_encoding``, but with the batch dimension squeezed out so that
they can be collated across a batch at training time.

Usage (from the project root):
    python main.py precompute --config configs/nuclei_step0.json \\
        --embeddings-dir data/nuclei_embeddings [--split train|val|all]
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .config import Config
from .transformers_compat import AutoProcessor, Sam3Model

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def precompute(cfg: Config, output_dir: Path, split: str = "all") -> None:
    """Extract and save vision encoder features for PanopTILs images.

    Args:
        cfg:        Full training config (used for model name and data paths).
        output_dir: Directory where ``<stem>.pt`` files will be written.
        split:      Which split to process: ``"train"``, ``"val"``, or ``"all"``
                    (default).  ``"all"`` processes both train and val stems.
    """
    device = _pick_device()
    logger.info("Precomputing on device: %s", device)

    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ model
    logger.info("Loading vision encoder from %s", cfg.train.pretrained_model)
    model = Sam3Model.from_pretrained(cfg.train.pretrained_model)
    enc = model.vision_encoder.eval().to(device)
    # Free every other sub-module to save memory — we only need the encoder
    del model.text_encoder, model.geometry_encoder, model.detr_encoder
    del model.detr_decoder, model.mask_decoder

    processor = AutoProcessor.from_pretrained(cfg.train.pretrained_model)

    # ------------------------------------------------------------------ stems
    all_stems = _collect_stems(cfg, split)
    logger.info("Images to embed: %d", len(all_stems))

    rgbs_dir = Path(cfg.data.panoptils_rgbs_dir)

    done = skipped = errors = 0
    for i, stem in enumerate(all_stems, 1):
        save_path = output_dir / f"{stem}.pt"

        if save_path.exists():
            skipped += 1
            continue

        try:
            _embed_one(stem, rgbs_dir, enc, processor, device, save_path)
            done += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to embed %s: %s", stem, exc)
            errors += 1

        if i % 100 == 0 or i == len(all_stems):
            logger.info(
                "Progress: %d/%d  (done=%d, skipped=%d, errors=%d)",
                i, len(all_stems), done, skipped, errors,
            )

    logger.info(
        "Finished. done=%d, skipped=%d (already existed), errors=%d",
        done, skipped, errors,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _collect_stems(cfg: Config, split: str) -> list[str]:
    stems: list[str] = []
    files: list[str] = []

    if split in ("train", "all"):
        files.append(cfg.data.panoptils_train_stems)
    if split in ("val", "all"):
        files.append(cfg.data.panoptils_val_stems)

    for path_str in files:
        p = Path(path_str)
        if p.exists():
            stems.extend(json.loads(p.read_text()))
        else:
            logger.warning("Stems file not found, skipping: %s", path_str)

    return stems


@torch.no_grad()
def _embed_one(
    stem: str,
    rgbs_dir: Path,
    encoder: torch.nn.Module,
    processor: Any,
    device: torch.device,
    save_path: Path,
) -> None:
    """Run the vision encoder on one image and save the FPN features."""
    image = Image.open(rgbs_dir / f"{stem}.png").convert("RGB")
    proc = processor(images=image, return_tensors="pt")
    pixel_values = proc["pixel_values"].to(device)

    vision_out = encoder(pixel_values)

    # Squeeze the batch dim (batch=1) so each tensor is [C, H, W] (or [seq, C]).
    # The embedding collate_fn will re-add the batch dim via torch.stack.
    torch.save(
        {
            "fpn_hidden_states": tuple(
                t.squeeze(0).cpu() for t in vision_out.fpn_hidden_states
            ),
            "fpn_position_encoding": tuple(
                t.squeeze(0).cpu() for t in vision_out.fpn_position_encoding
            ),
        },
        save_path,
    )
