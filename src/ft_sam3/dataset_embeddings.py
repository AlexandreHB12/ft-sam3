"""Dataset that loads precomputed SAM3 vision embeddings + PanopTILs labels.

Each sample contains the precomputed FPN tensors saved by
:mod:`ft_sam3.precompute` plus the instance labels reconstructed from the
PanopTILs CSV polygons.

This is the only training dataset used by the repo:

    GPU session (once):
        python main.py precompute --config configs/nuclei_step0.json \\
            --embeddings-dir data/nuclei_embeddings

    Local training (repeated):
        python main.py train --config configs/nuclei_step0.json \\
            --embeddings-dir data/nuclei_embeddings

Sample dict keys
----------------
``fpn_hidden_states``
    ``tuple[torch.FloatTensor, ...]`` — one tensor per FPN level,
    each of shape ``[C_i, H_i, W_i]`` (no batch dimension).
``fpn_position_encoding``
    ``tuple[torch.FloatTensor, ...]`` — same structure.
``masks``   ``(N, H, W) float32``
``boxes``   ``(N, 4) float32``  normalised cxcywh
``class_ids`` ``(N,) long``
``image_id``  ``str``
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

BLOOD_REGION_CLASS = 6
MIN_NUCLEUS_AREA = 8
PANOPTILS_IMAGE_SIZE = 1024


def _rasterise_polygon(
    xs: list[float], ys: list[float], width: int, height: int
) -> np.ndarray:
    """Rasterise a polygon to a binary mask via PIL."""
    image = Image.new("L", (width, height), 0)
    polygon = list(zip(xs, ys))
    ImageDraw.Draw(image).polygon(polygon, fill=1)
    return np.asarray(image, dtype=np.uint8)


class PanopTILsEmbeddingDataset(Dataset):
    """Loads precomputed FPN embeddings and computes instance labels on-the-fly.

    Args:
        image_stems:     List of PanopTILs image stems to include.
        embeddings_dir:  Directory containing one ``<stem>.pt`` per image.
        masks_dir:       Original PanopTILs ``masks/`` directory (needed for
                         blood-region exclusion only).
        csv_dir:         Original PanopTILs ``csv/`` directory.
        exclude_blood:   Skip nuclei whose centroid falls inside a blood region.
        max_instances:   Maximum number of instances to keep per image.
        min_nucleus_area: Minimum area in pixels; smaller polygons are dropped.
    """

    def __init__(
        self,
        image_stems: list[str],
        embeddings_dir: str | Path,
        masks_dir: str | Path,
        csv_dir: str | Path,
        *,
        exclude_blood: bool = True,
        max_instances: int = 200,
        min_nucleus_area: int = MIN_NUCLEUS_AREA,
    ) -> None:
        self.embeddings_dir = Path(embeddings_dir)
        self.masks_dir = Path(masks_dir)
        self.csv_dir = Path(csv_dir)
        self.exclude_blood = exclude_blood
        self.max_instances = max_instances
        self.min_nucleus_area = min_nucleus_area
        self.image_stems = image_stems

        logger.info(
            "PanopTILsEmbeddingDataset: %d images, embeddings_dir=%s",
            len(self.image_stems),
            self.embeddings_dir,
        )

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.image_stems)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        stem = self.image_stems[idx]
        w = h = PANOPTILS_IMAGE_SIZE

        # ---------- precomputed vision embeddings ----------
        emb = torch.load(
            self.embeddings_dir / f"{stem}.pt",
            map_location="cpu",
            weights_only=True,
        )
        # Each tensor in the tuples has shape [C_i, H_i, W_i]
        fpn_hidden_states: tuple[torch.Tensor, ...] = emb["fpn_hidden_states"]
        fpn_position_encoding: tuple[torch.Tensor, ...] = emb[
            "fpn_position_encoding"
        ]

        # ---------- blood–region mask (for exclusion) ----------
        region_mask: np.ndarray | None = None
        if self.exclude_blood:
            mask_arr = np.array(Image.open(self.masks_dir / f"{stem}.png"))
            region_mask = mask_arr[:, :, 0]

        # ---------- instance labels from CSV ----------
        csv_path = self.csv_dir / f"{stem}.csv"
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))

        instance_masks: list[np.ndarray] = []
        boxes: list[list[float]] = []

        for row in rows:
            xs_str = row["coords_x"].strip()
            ys_str = row["coords_y"].strip()
            if not xs_str or not ys_str:
                continue

            xs = [float(v) for v in xs_str.split(",")]
            ys = [float(v) for v in ys_str.split(",")]

            if len(xs) < 3:
                continue  # degenerate polygon

            inst_mask = _rasterise_polygon(xs, ys, w, h)
            area = int(inst_mask.sum())
            if area < self.min_nucleus_area:
                continue

            if self.exclude_blood and region_mask is not None:
                inst_pixels = inst_mask > 0
                blood_overlap = int(
                    (region_mask[inst_pixels] == BLOOD_REGION_CLASS).sum()
                )
                if blood_overlap > area * 0.5:
                    continue

            left = float(row["left"])
            right = float(row["right"])
            top = float(row["top"])
            bottom = float(row["bottom"])

            cx = (left + right) / 2.0 / w
            cy = (top + bottom) / 2.0 / h
            bw_n = (right - left + 1) / w
            bh_n = (bottom - top + 1) / h

            instance_masks.append(inst_mask)
            boxes.append([cx, cy, bw_n, bh_n])

            if len(instance_masks) >= self.max_instances:
                break

        # ---------- assemble tensors ----------
        n = len(instance_masks)
        if n > 0:
            masks_tensor = torch.as_tensor(
                np.stack(instance_masks), dtype=torch.float32
            )
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
        else:
            masks_tensor = torch.zeros(0, h, w, dtype=torch.float32)
            boxes_tensor = torch.zeros(0, 4, dtype=torch.float32)

        return {
            "fpn_hidden_states": fpn_hidden_states,
            "fpn_position_encoding": fpn_position_encoding,
            "masks": masks_tensor,
            "boxes": boxes_tensor,
            "class_ids": torch.zeros(n, dtype=torch.long),
            "image_id": stem,
        }


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------

def embedding_collate_fn(batch: list[dict]) -> dict[str, Any]:
    """Collate a list of embedding-dataset samples into a batched dict.

    FPN tensors at each level are stacked along a new leading batch dimension.
    Instance tensors (masks/boxes/class_ids) are zero-padded to the maximum
    instance count in the batch, matching the format of
    :func:`~ft_sam3.dataset_panoptils.panoptils_collate_fn`.
    """
    n_levels = len(batch[0]["fpn_hidden_states"])

    # Stack each FPN level across the batch: [C_i, H_i, W_i] → [B, C_i, H_i, W_i]
    fpn_hs = [
        torch.stack([s["fpn_hidden_states"][i] for s in batch], dim=0)
        for i in range(n_levels)
    ]
    fpn_pe = [
        torch.stack([s["fpn_position_encoding"][i] for s in batch], dim=0)
        for i in range(n_levels)
    ]

    # Pad variable-length instance tensors
    max_inst = max(s["masks"].shape[0] for s in batch)
    max_inst = max(max_inst, 1)

    padded_masks, padded_boxes, padded_classes, valid_mask = [], [], [], []

    for s in batch:
        n = s["masks"].shape[0]
        pad_n = max_inst - n
        h, w = s["masks"].shape[-2:]

        if n > 0:
            padded_masks.append(
                torch.cat([s["masks"], torch.zeros(pad_n, h, w)]) if pad_n else s["masks"]
            )
            padded_boxes.append(
                torch.cat([s["boxes"], torch.zeros(pad_n, 4)]) if pad_n else s["boxes"]
            )
            padded_classes.append(
                torch.cat([s["class_ids"], torch.full((pad_n,), -1, dtype=torch.long)])
                if pad_n
                else s["class_ids"]
            )
        else:
            padded_masks.append(torch.zeros(max_inst, h, w))
            padded_boxes.append(torch.zeros(max_inst, 4))
            padded_classes.append(torch.full((max_inst,), -1, dtype=torch.long))

        m = torch.zeros(max_inst, dtype=torch.bool)
        m[:n] = True
        valid_mask.append(m)

    return {
        "fpn_hidden_states": fpn_hs,
        "fpn_position_encoding": fpn_pe,
        "masks": torch.stack(padded_masks),
        "boxes": torch.stack(padded_boxes),
        "class_ids": torch.stack(padded_classes),
        "valid_mask": torch.stack(valid_mask),
        "image_ids": [s["image_id"] for s in batch],
    }
