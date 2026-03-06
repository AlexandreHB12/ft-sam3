from __future__ import annotations

import csv

import numpy as np
import torch
from PIL import Image

from src.ft_sam3.dataset_embeddings import (
    BLOOD_REGION_CLASS,
    PANOPTILS_IMAGE_SIZE,
    PanopTILsEmbeddingDataset,
    _rasterise_polygon,
    embedding_collate_fn,
)


def _write_embeddings(path, levels: int = 2) -> None:
    hidden_states = tuple(
        torch.full((2, 4, 4), fill_value=float(index + 1))
        for index in range(levels)
    )
    position_encoding = tuple(
        torch.full((2, 4, 4), fill_value=float(index + 10))
        for index in range(levels)
    )
    torch.save(
        {
            "fpn_hidden_states": hidden_states,
            "fpn_position_encoding": position_encoding,
        },
        path,
    )


def _write_csv(path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["coords_x", "coords_y", "left", "right", "top", "bottom"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_mask(path, blood_region: tuple[slice, slice] | None = None) -> None:
    mask = np.zeros((PANOPTILS_IMAGE_SIZE, PANOPTILS_IMAGE_SIZE, 3), dtype=np.uint8)
    if blood_region is not None:
        ys, xs = blood_region
        mask[ys, xs, 0] = BLOOD_REGION_CLASS
    Image.fromarray(mask).save(path)


def test_rasterise_polygon_fills_interior_pixels() -> None:
    mask = _rasterise_polygon([1, 1, 4, 4], [1, 4, 4, 1], width=8, height=8)

    assert mask.shape == (8, 8)
    assert mask.dtype == np.uint8
    assert mask.sum() > 0
    assert mask[2, 2] == 1


def test_dataset_item_filters_invalid_rows_and_blood_regions(tmp_path) -> None:
    stem = "sample"
    embeddings_dir = tmp_path / "embeddings"
    masks_dir = tmp_path / "masks"
    csv_dir = tmp_path / "csv"
    embeddings_dir.mkdir()
    masks_dir.mkdir()
    csv_dir.mkdir()

    _write_embeddings(embeddings_dir / f"{stem}.pt")
    _write_mask(masks_dir / f"{stem}.png", blood_region=(slice(0, 32), slice(0, 32)))
    _write_csv(
        csv_dir / f"{stem}.csv",
        [
            {"coords_x": "", "coords_y": "", "left": "0", "right": "0", "top": "0", "bottom": "0"},
            {"coords_x": "1,2", "coords_y": "1,2", "left": "1", "right": "2", "top": "1", "bottom": "2"},
            {"coords_x": "10,10,11", "coords_y": "10,11,10", "left": "10", "right": "11", "top": "10", "bottom": "11"},
            {"coords_x": "2,2,12,12", "coords_y": "2,12,12,2", "left": "2", "right": "12", "top": "2", "bottom": "12"},
            {"coords_x": "100,100,110,110", "coords_y": "100,110,110,100", "left": "100", "right": "110", "top": "100", "bottom": "110"},
        ],
    )

    dataset = PanopTILsEmbeddingDataset(
        image_stems=[stem],
        embeddings_dir=embeddings_dir,
        masks_dir=masks_dir,
        csv_dir=csv_dir,
        exclude_blood=True,
        max_instances=5,
        min_nucleus_area=8,
    )

    item = dataset[0]

    assert len(dataset) == 1
    assert item["image_id"] == stem
    assert len(item["fpn_hidden_states"]) == 2
    assert item["masks"].shape == (1, PANOPTILS_IMAGE_SIZE, PANOPTILS_IMAGE_SIZE)
    assert item["boxes"].shape == (1, 4)
    assert item["class_ids"].tolist() == [0]
    assert item["boxes"][0].tolist() == [
        210 / 2 / PANOPTILS_IMAGE_SIZE,
        210 / 2 / PANOPTILS_IMAGE_SIZE,
        11 / PANOPTILS_IMAGE_SIZE,
        11 / PANOPTILS_IMAGE_SIZE,
    ]


def test_dataset_item_returns_empty_instance_tensors_when_no_rows_survive(tmp_path) -> None:
    stem = "empty"
    embeddings_dir = tmp_path / "embeddings"
    masks_dir = tmp_path / "masks"
    csv_dir = tmp_path / "csv"
    embeddings_dir.mkdir()
    masks_dir.mkdir()
    csv_dir.mkdir()

    _write_embeddings(embeddings_dir / f"{stem}.pt")
    _write_mask(masks_dir / f"{stem}.png")
    _write_csv(
        csv_dir / f"{stem}.csv",
        [
            {"coords_x": "", "coords_y": "", "left": "0", "right": "0", "top": "0", "bottom": "0"},
            {"coords_x": "1,2", "coords_y": "1,2", "left": "1", "right": "2", "top": "1", "bottom": "2"},
        ],
    )

    dataset = PanopTILsEmbeddingDataset(
        image_stems=[stem],
        embeddings_dir=embeddings_dir,
        masks_dir=masks_dir,
        csv_dir=csv_dir,
        exclude_blood=False,
        min_nucleus_area=50,
    )

    item = dataset[0]

    assert item["masks"].shape == (0, PANOPTILS_IMAGE_SIZE, PANOPTILS_IMAGE_SIZE)
    assert item["boxes"].shape == (0, 4)
    assert item["class_ids"].shape == (0,)


def test_dataset_item_respects_max_instances(tmp_path) -> None:
    stem = "capped"
    embeddings_dir = tmp_path / "embeddings"
    masks_dir = tmp_path / "masks"
    csv_dir = tmp_path / "csv"
    embeddings_dir.mkdir()
    masks_dir.mkdir()
    csv_dir.mkdir()

    _write_embeddings(embeddings_dir / f"{stem}.pt")
    _write_mask(masks_dir / f"{stem}.png")
    _write_csv(
        csv_dir / f"{stem}.csv",
        [
            {"coords_x": "10,10,20,20", "coords_y": "10,20,20,10", "left": "10", "right": "20", "top": "10", "bottom": "20"},
            {"coords_x": "100,100,110,110", "coords_y": "100,110,110,100", "left": "100", "right": "110", "top": "100", "bottom": "110"},
        ],
    )

    dataset = PanopTILsEmbeddingDataset(
        image_stems=[stem],
        embeddings_dir=embeddings_dir,
        masks_dir=masks_dir,
        csv_dir=csv_dir,
        exclude_blood=False,
        max_instances=1,
    )

    item = dataset[0]

    assert item["masks"].shape[0] == 1
    assert item["boxes"].shape[0] == 1


def test_embedding_collate_fn_stacks_levels_and_pads_instances() -> None:
    sample_a = {
        "fpn_hidden_states": (torch.ones(2, 2, 2), torch.ones(1, 1, 1)),
        "fpn_position_encoding": (torch.full((2, 2, 2), 2.0), torch.full((1, 1, 1), 3.0)),
        "masks": torch.ones(2, 4, 4),
        "boxes": torch.tensor([[0.2, 0.2, 0.3, 0.3], [0.6, 0.6, 0.2, 0.2]]),
        "class_ids": torch.tensor([0, 0], dtype=torch.long),
        "image_id": "a",
    }
    sample_b = {
        "fpn_hidden_states": (torch.zeros(2, 2, 2), torch.zeros(1, 1, 1)),
        "fpn_position_encoding": (torch.full((2, 2, 2), 4.0), torch.full((1, 1, 1), 5.0)),
        "masks": torch.zeros(0, 4, 4),
        "boxes": torch.zeros(0, 4),
        "class_ids": torch.zeros(0, dtype=torch.long),
        "image_id": "b",
    }

    batch = embedding_collate_fn([sample_a, sample_b])

    assert len(batch["fpn_hidden_states"]) == 2
    assert batch["fpn_hidden_states"][0].shape == (2, 2, 2, 2)
    assert batch["fpn_position_encoding"][1].shape == (2, 1, 1, 1)
    assert batch["masks"].shape == (2, 2, 4, 4)
    assert batch["boxes"].shape == (2, 2, 4)
    assert batch["class_ids"].tolist() == [[0, 0], [-1, -1]]
    assert batch["valid_mask"].tolist() == [[True, True], [False, False]]
    assert batch["image_ids"] == ["a", "b"]