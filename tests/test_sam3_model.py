from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from src.ft_sam3.config import Config
from src.ft_sam3.models.sam3_ft import Sam3ForFineTuning
from src.ft_sam3.transformers_compat import Sam3VisionEncoderOutput


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, text, return_tensors, padding, max_length, truncation):
        self.calls.append(
            {
                "text": text,
                "return_tensors": return_tensors,
                "padding": padding,
                "max_length": max_length,
                "truncation": truncation,
            }
        )
        return {
            "input_ids": torch.tensor([[11, 12, 13]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }


class FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()


class FakeSubmodule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))


class FakeSam3Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_encoder = FakeSubmodule()
        self.text_encoder = FakeSubmodule()
        self.geometry_encoder = FakeSubmodule()
        self.detr_encoder = FakeSubmodule()
        self.detr_decoder = FakeSubmodule()
        self.mask_decoder = FakeSubmodule()
        self.calls: list[dict[str, object]] = []

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        batch_size = kwargs["input_ids"].shape[0]
        return SimpleNamespace(
            pred_masks=torch.ones(batch_size, 2, 4, 4),
            pred_boxes=torch.ones(batch_size, 2, 4),
            pred_logits=torch.ones(batch_size, 2),
            presence_logits=torch.zeros(batch_size, 2),
            semantic_seg=torch.zeros(batch_size, 1, 4, 4),
        )


def _build_model(monkeypatch, cfg: Config) -> Sam3ForFineTuning:
    processor = FakeProcessor()
    model = FakeSam3Model()

    monkeypatch.setattr(
        "src.ft_sam3.models.sam3_ft.AutoProcessor.from_pretrained",
        lambda _: processor,
    )
    monkeypatch.setattr(
        "src.ft_sam3.models.sam3_ft.Sam3Model.from_pretrained",
        lambda _: model,
    )

    wrapped = Sam3ForFineTuning(cfg)
    wrapped._fake_processor = processor
    wrapped._fake_model = model
    return wrapped


def test_model_initialization_freezes_requested_modules_and_caches_vocab(monkeypatch) -> None:
    cfg = Config()
    cfg.vocab.class_names = ["nucleus", "stroma"]
    cfg.freeze.freeze_vision_encoder = True
    cfg.freeze.freeze_text_encoder = True

    wrapped = _build_model(monkeypatch, cfg)

    assert wrapped._fake_processor.tokenizer.calls[0]["text"] == "nucleus. stroma"
    assert wrapped._vocab_input_ids.tolist() == [[11, 12, 13]]
    assert wrapped._vocab_attention_mask.tolist() == [[1, 1, 1]]
    assert not wrapped.model.vision_encoder.weight.requires_grad
    assert not wrapped.model.text_encoder.weight.requires_grad
    assert wrapped.model.detr_decoder.weight.requires_grad


def test_model_forward_expands_cached_tokens_to_batch_size(monkeypatch) -> None:
    cfg = Config()
    wrapped = _build_model(monkeypatch, cfg)
    vision_embeds = Sam3VisionEncoderOutput(
        fpn_hidden_states=(torch.ones(2, 4, 4, 4),),
        fpn_position_encoding=(torch.zeros(2, 4, 4, 4),),
    )

    outputs = wrapped(vision_embeds)
    last_call = wrapped._fake_model.calls[-1]

    assert outputs["pred_logits"].shape == (2, 2)
    assert last_call["input_ids"].shape == (2, 3)
    assert last_call["attention_mask"].shape == (2, 3)
    assert last_call["vision_embeds"] is vision_embeds


def test_get_param_groups_returns_only_trainable_parameters(monkeypatch) -> None:
    cfg = Config()
    cfg.train.learning_rate = 5e-4
    wrapped = _build_model(monkeypatch, cfg)

    param_groups = wrapped.get_param_groups()
    params = param_groups[0]["params"]

    assert param_groups[0]["lr"] == 5e-4
    assert params
    assert all(param.requires_grad for param in params)