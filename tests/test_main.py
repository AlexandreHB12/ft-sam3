from __future__ import annotations

import sys
import types
from argparse import Namespace

import main as main_mod

from src.ft_sam3.config import Config


def test_build_config_applies_cli_overrides(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    Config().save(config_path)

    args = Namespace(
        config=str(config_path),
        vocab=["nucleus", "stroma"],
        data_dir=str(tmp_path / "data"),
        epochs=7,
        batch_size=3,
        lr=3e-4,
        output_dir=str(tmp_path / "out"),
        max_samples=9,
        embeddings_dir=str(tmp_path / "embeddings"),
    )

    cfg = main_mod._build_config(args)

    assert cfg.vocab.class_names == ["nucleus", "stroma"]
    assert cfg.data.panoptils_rgbs_dir.endswith("data/rgbs")
    assert cfg.data.panoptils_masks_dir.endswith("data/masks")
    assert cfg.data.panoptils_csv_dir.endswith("data/csv")
    assert cfg.train.num_epochs == 7
    assert cfg.train.batch_size == 3
    assert cfg.train.learning_rate == 3e-4
    assert cfg.train.output_dir == str(tmp_path / "out")
    assert cfg.data.max_train_samples == 9
    assert cfg.data.max_val_samples == 9
    assert cfg.data.panoptils_embeddings_dir == str(tmp_path / "embeddings")


def test_cmd_precompute_builds_config_and_delegates(monkeypatch, tmp_path) -> None:
    captured = {}
    fake_module = types.SimpleNamespace(
        precompute=lambda cfg, output_dir, split: captured.update(
            {"cfg": cfg, "output_dir": output_dir, "split": split}
        )
    )
    monkeypatch.setitem(sys.modules, "src.ft_sam3.precompute", fake_module)

    expected_cfg = Config()
    monkeypatch.setattr(main_mod, "_build_config", lambda args: expected_cfg)

    args = Namespace(embeddings_dir=str(tmp_path / "embeddings"), split="val")
    main_mod.cmd_precompute(args)

    assert captured["cfg"] is expected_cfg
    assert captured["output_dir"] == tmp_path / "embeddings"
    assert captured["split"] == "val"


def test_cmd_train_builds_config_and_delegates(monkeypatch) -> None:
    captured = {}
    fake_module = types.SimpleNamespace(train=lambda cfg: captured.update({"cfg": cfg}))
    monkeypatch.setitem(sys.modules, "src.ft_sam3.trainer", fake_module)

    expected_cfg = Config()
    monkeypatch.setattr(main_mod, "_build_config", lambda args: expected_cfg)

    main_mod.cmd_train(Namespace())

    assert captured["cfg"] is expected_cfg


def test_main_dispatches_selected_subcommand(monkeypatch) -> None:
    called = {}
    args = Namespace(command="train")
    monkeypatch.setattr(main_mod, "_parse_args", lambda: args)
    monkeypatch.setattr(main_mod, "cmd_train", lambda incoming: called.update({"args": incoming}))

    main_mod.main()

    assert called["args"] is args