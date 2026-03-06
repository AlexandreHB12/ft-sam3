from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_transformers_sam3_stubs() -> None:
    try:
        import transformers  # type: ignore
    except ImportError:
        transformers = types.ModuleType("transformers")
        sys.modules["transformers"] = transformers

    def _get_or_none(module: object, name: str):
        try:
            return getattr(module, name)
        except Exception:
            return None

    if _get_or_none(transformers, "AutoProcessor") is None:
        class AutoProcessor:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                raise NotImplementedError

        transformers.AutoProcessor = AutoProcessor

    if _get_or_none(transformers, "Sam3Model") is None:
        class Sam3Model:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                raise NotImplementedError

        transformers.Sam3Model = Sam3Model

    try:
        from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput  # noqa: F401
        return
    except Exception:
        pass

    models_mod = sys.modules.setdefault(
        "transformers.models", types.ModuleType("transformers.models")
    )
    sam3_mod = sys.modules.setdefault(
        "transformers.models.sam3", types.ModuleType("transformers.models.sam3")
    )
    modeling_mod = sys.modules.setdefault(
        "transformers.models.sam3.modeling_sam3",
        types.ModuleType("transformers.models.sam3.modeling_sam3"),
    )

    @dataclass
    class Sam3VisionEncoderOutput:
        fpn_hidden_states: tuple
        fpn_position_encoding: tuple

    modeling_mod.Sam3VisionEncoderOutput = Sam3VisionEncoderOutput
    sam3_mod.modeling_sam3 = modeling_mod
    models_mod.sam3 = sam3_mod

    transformers = sys.modules["transformers"]
    transformers.models = models_mod


_ensure_transformers_sam3_stubs()