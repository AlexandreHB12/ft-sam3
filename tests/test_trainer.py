from __future__ import annotations

import json
from contextlib import nullcontext

import torch
from torch import nn

from src.ft_sam3.config import Config
from src.ft_sam3 import trainer as trainer_mod


class FakeDataset:
    def __init__(self, image_stems, **kwargs) -> None:
        self.image_stems = image_stems

    def __len__(self) -> int:
        return len(self.image_stems)

    def __getitem__(self, index: int):
        raise AssertionError("Dataset iteration is not needed in this test")


def test_build_dataloaders_requires_embeddings_directory() -> None:
    cfg = Config()
    cfg.data.panoptils_embeddings_dir = None

    try:
        trainer_mod._build_dataloaders(cfg)
    except ValueError as exc:
        assert "panoptils_embeddings_dir" in str(exc)
    else:
        raise AssertionError("Expected a ValueError when embeddings_dir is missing")


def test_build_dataloaders_applies_sample_limits(monkeypatch, tmp_path) -> None:
    embeddings_dir = tmp_path / "embeddings"
    embeddings_dir.mkdir()
    train_stems = tmp_path / "train.json"
    val_stems = tmp_path / "val.json"
    train_stems.write_text(json.dumps(["a", "b", "c"]))
    val_stems.write_text(json.dumps(["v1", "v2"]))

    cfg = Config()
    cfg.data.panoptils_embeddings_dir = str(embeddings_dir)
    cfg.data.panoptils_train_stems = str(train_stems)
    cfg.data.panoptils_val_stems = str(val_stems)
    cfg.data.max_train_samples = 2
    cfg.data.max_val_samples = 1
    cfg.train.batch_size = 1

    monkeypatch.setattr(trainer_mod, "PanopTILsEmbeddingDataset", FakeDataset)

    train_dl, val_dl = trainer_mod._build_dataloaders(cfg)

    assert train_dl.dataset.image_stems == ["a", "b"]
    assert val_dl is not None
    assert val_dl.dataset.image_stems == ["v1"]


def test_prepare_batch_wraps_precomputed_embeddings_on_target_device() -> None:
    batch = {
        "fpn_hidden_states": [torch.ones(2, 3, 4, 4)],
        "fpn_position_encoding": [torch.zeros(2, 3, 4, 4)],
        "masks": torch.ones(2, 1, 4, 4),
        "boxes": torch.ones(2, 1, 4),
        "class_ids": torch.zeros(2, 1, dtype=torch.long),
        "valid_mask": torch.ones(2, 1, dtype=torch.bool),
    }

    prepared = trainer_mod._prepare_batch(batch, None, torch.device("cpu"))

    assert prepared["gt_masks"].device.type == "cpu"
    assert prepared["vision_embeds"].fpn_hidden_states[0].shape == (2, 3, 4, 4)
    assert prepared["vision_embeds"].fpn_position_encoding[0].shape == (2, 3, 4, 4)


def test_autocast_uses_torch_autocast_for_cuda_and_nullcontext_for_cpu(monkeypatch) -> None:
    cfg = Config()
    cfg.train.use_amp = True
    cfg.train.amp_dtype = "float16"

    calls = []

    class SentinelContext:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(torch, "autocast", lambda **kwargs: calls.append(kwargs) or SentinelContext(**kwargs))

    cuda_ctx = trainer_mod._autocast(torch.device("cuda"), cfg)
    cpu_ctx = trainer_mod._autocast(torch.device("cpu"), cfg)

    assert isinstance(cuda_ctx, SentinelContext)
    assert calls == [{"device_type": "cuda", "dtype": torch.float16}]
    assert isinstance(cpu_ctx, type(nullcontext()))


def test_train_one_epoch_steps_optimizer_and_scheduler(monkeypatch) -> None:
    cfg = Config()
    cfg.train.gradient_accumulation_steps = 2
    cfg.train.log_every_n_steps = 100
    cfg.train.max_grad_norm = 0.0

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def forward(self, vision_embeds):
            value = self.weight
            return {
                "pred_logits": value.reshape(1, 1),
                "pred_boxes": value.repeat(1, 1, 4),
                "pred_masks": value.repeat(1, 1, 2, 2),
            }

    class DummyCriterion(nn.Module):
        def forward(self, **kwargs):
            loss = kwargs["pred_logits"].sum()
            return {"loss_total": loss, "loss_class": loss}

    class DummyScheduler:
        def __init__(self) -> None:
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    model = DummyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = DummyScheduler()
    train_dl = [{"batch": 1}, {"batch": 2}]

    monkeypatch.setattr(trainer_mod, "_prepare_batch", lambda batch, processor, device: {"vision_embeds": object(), "gt_boxes": None, "gt_masks": None, "gt_class_ids": None, "valid_mask": None})
    monkeypatch.setattr(trainer_mod, "_autocast", lambda device, cfg: nullcontext())

    metrics = trainer_mod._train_one_epoch(
        model=model,
        criterion=DummyCriterion(),
        optimizer=optimizer,
        scheduler=scheduler,
        train_dl=train_dl,
        device=torch.device("cpu"),
        scaler=None,
        cfg=cfg,
        epoch=1,
    )

    assert scheduler.steps == 1
    assert metrics["loss_total"] > 0
    assert model.weight.item() != 1.0


def test_validate_averages_loss_values(monkeypatch) -> None:
    cfg = Config()

    class DummyModel(nn.Module):
        def forward(self, vision_embeds):
            return {
                "pred_logits": torch.ones(1, 1),
                "pred_boxes": torch.ones(1, 1, 4),
                "pred_masks": torch.ones(1, 1, 2, 2),
            }

    class DummyCriterion(nn.Module):
        def forward(self, **kwargs):
            return {"loss_total": torch.tensor(2.0), "loss_mask_bce": torch.tensor(1.0)}

    monkeypatch.setattr(trainer_mod, "_prepare_batch", lambda batch, processor, device: {"vision_embeds": object(), "gt_boxes": None, "gt_masks": None, "gt_class_ids": None, "valid_mask": None})
    monkeypatch.setattr(trainer_mod, "_autocast", lambda device, cfg: nullcontext())

    metrics = trainer_mod._validate(
        model=DummyModel(),
        criterion=DummyCriterion(),
        val_dl=[{"batch": 1}, {"batch": 2}],
        device=torch.device("cpu"),
        cfg=cfg,
    )

    assert metrics == {"loss_total": 2.0, "loss_mask_bce": 1.0}


def test_train_writes_expected_artifacts(monkeypatch, tmp_path) -> None:
    cfg = Config()
    cfg.train.output_dir = str(tmp_path / "outputs")
    cfg.train.num_epochs = 2
    cfg.train.eval_every_n_epochs = 1
    cfg.train.save_every_n_epochs = 1
    cfg.train.gradient_accumulation_steps = 1
    cfg.train.use_amp = False

    class FakeModel(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def to(self, device):
            return self

        def get_param_groups(self):
            return [{"params": [self.weight], "lr": cfg.train.learning_rate}]

        def state_dict(self):
            return {"weight": self.weight.detach().clone()}

    class FakeCriterion(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()

        def to(self, device):
            return self

    monkeypatch.setattr(trainer_mod, "Sam3ForFineTuning", FakeModel)
    monkeypatch.setattr(trainer_mod, "Sam3FineTuningLoss", FakeCriterion)
    monkeypatch.setattr(trainer_mod, "_build_dataloaders", lambda cfg: ([{"batch": 1}], [{"batch": 1}]))
    monkeypatch.setattr(trainer_mod, "_train_one_epoch", lambda *args, **kwargs: {"loss_total": 1.0})

    val_losses = iter([{"loss_total": 0.5}, {"loss_total": 0.7}])
    monkeypatch.setattr(trainer_mod, "_validate", lambda *args, **kwargs: next(val_losses))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    trainer_mod.train(cfg)

    out_dir = tmp_path / "outputs"
    assert (out_dir / "config.json").exists()
    assert (out_dir / "best_model.pt").exists()
    assert (out_dir / "checkpoint_epoch1.pt").exists()
    assert (out_dir / "checkpoint_epoch2.pt").exists()
    assert (out_dir / "final_model.pt").exists()