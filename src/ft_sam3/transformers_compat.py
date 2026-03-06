"""Compatibility helpers for optional SAM3 symbols from Transformers.

This repo only needs SAM3 objects at runtime for precompute and model loading,
but test collection should still work in environments where the installed
Transformers package exposes incomplete or unavailable SAM3 support.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class _UnavailableFactory:
    """Placeholder class that raises a clear error when used at runtime."""

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any):
        raise ModuleNotFoundError(
            "SAM3 support is unavailable in the installed transformers package. "
            "Install a transformers build that provides Sam3Model and its "
            "dependencies to run this code path."
        )


try:
    from transformers import AutoProcessor as _AutoProcessor
except Exception:
    _AutoProcessor = _UnavailableFactory


try:
    from transformers import Sam3Model as _Sam3Model
except Exception:
    _Sam3Model = _UnavailableFactory


try:
    from transformers.models.sam3.modeling_sam3 import (
        Sam3VisionEncoderOutput as _Sam3VisionEncoderOutput,
    )
except Exception:
    @dataclass
    class _Sam3VisionEncoderOutput:
        fpn_hidden_states: tuple[Any, ...]
        fpn_position_encoding: tuple[Any, ...]


AutoProcessor: Any = _AutoProcessor
Sam3Model: Any = _Sam3Model
Sam3VisionEncoderOutput: Any = _Sam3VisionEncoderOutput

__all__ = ["AutoProcessor", "Sam3Model", "Sam3VisionEncoderOutput"]