from __future__ import annotations

from src.ft_sam3 import __version__
from src.ft_sam3.models import Sam3ForFineTuning
from src.ft_sam3.models.sam3_ft import Sam3ForFineTuning as Sam3ForFineTuningImpl


def test_package_exposes_version() -> None:
    assert __version__ == "0.1.0"


def test_models_package_reexports_sam3_wrapper() -> None:
    assert Sam3ForFineTuning is Sam3ForFineTuningImpl