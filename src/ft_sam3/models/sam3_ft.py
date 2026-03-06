"""SAM3 wrapper for decoder fine-tuning from precomputed vision embeddings."""

from __future__ import annotations

import logging

import torch.nn as nn

from ..config import Config, FreezeConfig
from ..transformers_compat import (
    AutoProcessor,
    Sam3Model,
    Sam3VisionEncoderOutput,
)

logger = logging.getLogger(__name__)


class Sam3ForFineTuning(nn.Module):
    """Thin training wrapper around ``Sam3Model``."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.cfg = config

        logger.info("Loading pretrained SAM3 from %s", config.train.pretrained_model)
        self.model = Sam3Model.from_pretrained(config.train.pretrained_model)
        self.processor = AutoProcessor.from_pretrained(config.train.pretrained_model)

        self._apply_freezing(config.freeze)
        self._cache_vocab_tokens()

    # ------------------------------------------------------------------
    # Freezing
    # ------------------------------------------------------------------

    @staticmethod
    def _freeze(module: nn.Module) -> None:
        for p in module.parameters():
            p.requires_grad = False

    def _apply_freezing(self, freeze: FreezeConfig) -> None:
        if freeze.freeze_vision_encoder:
            logger.info("Freezing vision encoder")
            self._freeze(self.model.vision_encoder)
        if freeze.freeze_text_encoder:
            logger.info("Freezing text encoder")
            self._freeze(self.model.text_encoder)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        logger.info(
            "Trainable parameters: %s / %s (%.1f%%)",
            f"{trainable:,}",
            f"{total:,}",
            100 * trainable / max(total, 1),
        )

    # ------------------------------------------------------------------
    # Vocabulary token cache
    # ------------------------------------------------------------------

    def _cache_vocab_tokens(self) -> None:
        """Tokenise vocabulary class names and store the token IDs as buffers.

        We join all class names into a single text prompt and tokenise once.
        The actual encoding (text encoder forward) happens inside Sam3Model on
        every forward call — this is fine because the text encoder is frozen and
        the text input is tiny compared to image processing.
        """
        text_prompt = ". ".join(self.cfg.vocab.class_names)
        logger.info("Tokenising vocabulary prompt: %r", text_prompt)

        tokens = self.processor.tokenizer(
            text_prompt,
            return_tensors="pt",
            padding="max_length",
            max_length=32,
            truncation=True,
        )
        # Shape: [1, seq_len] — expanded to [batch, seq_len] in forward()
        self.register_buffer("_vocab_input_ids", tokens["input_ids"])
        self.register_buffer("_vocab_attention_mask", tokens["attention_mask"])

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, vision_embeds: Sam3VisionEncoderOutput) -> dict[str, object]:
        """Run the decoder stack from precomputed vision embeddings."""
        batch_size = vision_embeds.fpn_hidden_states[0].shape[0]

        outputs = self.model(
            vision_embeds=vision_embeds,
            input_ids=self._vocab_input_ids.expand(batch_size, -1),
            attention_mask=self._vocab_attention_mask.expand(batch_size, -1),
        )

        return {
            "pred_masks": outputs.pred_masks,          # (B, Q, H, W)
            "pred_boxes": outputs.pred_boxes,           # (B, Q, 4)
            "pred_logits": outputs.pred_logits,         # (B, Q)
            "presence_logits": outputs.presence_logits,
            "semantic_seg": outputs.semantic_seg,
        }

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def get_param_groups(self) -> list[dict]:
        """Return the trainable parameters for decoder fine-tuning."""
        params = [param for param in self.parameters() if param.requires_grad]
        return [{"params": params, "lr": self.cfg.train.learning_rate}]
