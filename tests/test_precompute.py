from __future__ import annotations

from types import SimpleNamespace

import torch
from PIL import Image

from src.ft_sam3.config import Config
from src.ft_sam3 import precompute as precompute_mod


def test_pick_device_prefers_cuda_then_mps_then_cpu(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert precompute_mod._pick_device().type == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert precompute_mod._pick_device().type == "mps"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert precompute_mod._pick_device().type == "cpu"


def test_collect_stems_reads_requested_split_files(tmp_path) -> None:
    train_file = tmp_path / "train.json"
    val_file = tmp_path / "val.json"
    train_file.write_text('["train_a", "train_b"]')
    val_file.write_text('["val_a"]')

    cfg = Config()
    cfg.data.panoptils_train_stems = str(train_file)
    cfg.data.panoptils_val_stems = str(val_file)

    assert precompute_mod._collect_stems(cfg, "train") == ["train_a", "train_b"]
    assert precompute_mod._collect_stems(cfg, "val") == ["val_a"]
    assert precompute_mod._collect_stems(cfg, "all") == ["train_a", "train_b", "val_a"]


def test_embed_one_saves_squeezed_cpu_tensors(tmp_path) -> None:
    stem = "tile"
    rgbs_dir = tmp_path / "rgbs"
    rgbs_dir.mkdir()
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(rgbs_dir / f"{stem}.png")

    class FakeProcessor:
        def __call__(self, images, return_tensors):
            assert return_tensors == "pt"
            assert images.size == (8, 8)
            return {"pixel_values": torch.ones(1, 3, 2, 2)}

    class FakeEncoder:
        def __call__(self, pixel_values):
            assert tuple(pixel_values.shape) == (1, 3, 2, 2)
            return SimpleNamespace(
                fpn_hidden_states=(torch.ones(1, 2, 4, 4), torch.ones(1, 1, 2, 2) * 2),
                fpn_position_encoding=(torch.ones(1, 2, 4, 4) * 3, torch.ones(1, 1, 2, 2) * 4),
            )

    save_path = tmp_path / "tile.pt"
    precompute_mod._embed_one(
        stem=stem,
        rgbs_dir=rgbs_dir,
        encoder=FakeEncoder(),
        processor=FakeProcessor(),
        device=torch.device("cpu"),
        save_path=save_path,
    )

    payload = torch.load(save_path)

    assert save_path.exists()
    assert tuple(payload["fpn_hidden_states"][0].shape) == (2, 4, 4)
    assert tuple(payload["fpn_position_encoding"][1].shape) == (1, 2, 2)
    assert payload["fpn_hidden_states"][0].device.type == "cpu"


def test_precompute_skips_existing_files_and_continues_after_embed_errors(monkeypatch, tmp_path) -> None:
    cfg = Config()
    output_dir = tmp_path / "embeddings"
    output_dir.mkdir()
    (output_dir / "done.pt").write_bytes(b"already-here")

    class FakeEncoder:
        def eval(self):
            return self

        def to(self, device):
            return self

    class FakeModel:
        def __init__(self):
            self.vision_encoder = FakeEncoder()
            self.text_encoder = object()
            self.geometry_encoder = object()
            self.detr_encoder = object()
            self.detr_decoder = object()
            self.mask_decoder = object()

    calls: list[str] = []

    def fake_embed_one(stem, rgbs_dir, enc, processor, device, save_path):
        calls.append(stem)
        if stem == "broken":
            raise RuntimeError("boom")
        save_path.write_bytes(b"ok")

    monkeypatch.setattr(precompute_mod, "_pick_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(precompute_mod, "_collect_stems", lambda cfg, split: ["done", "new", "broken"])
    monkeypatch.setattr(precompute_mod.Sam3Model, "from_pretrained", lambda _: FakeModel())
    monkeypatch.setattr(precompute_mod.AutoProcessor, "from_pretrained", lambda _: object())
    monkeypatch.setattr(precompute_mod, "_embed_one", fake_embed_one)

    precompute_mod.precompute(cfg, output_dir, split="all")

    assert calls == ["new", "broken"]
    assert (output_dir / "new.pt").exists()
    assert not (output_dir / "broken.pt").exists()