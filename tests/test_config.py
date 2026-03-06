from __future__ import annotations

from src.ft_sam3.config import Config, DataConfig, FreezeConfig, TrainConfig, VocabularyConfig


def test_vocabulary_num_classes_reflects_class_names() -> None:
    vocab = VocabularyConfig(class_names=["nucleus", "stroma", "lymphocyte"])

    assert vocab.num_classes == 3


def test_config_save_and_load_round_trip(tmp_path) -> None:
    config = Config(
        data=DataConfig(
            panoptils_rgbs_dir="/tmp/rgbs",
            panoptils_embeddings_dir="/tmp/embeddings",
            max_train_samples=5,
        ),
        vocab=VocabularyConfig(class_names=["nucleus", "tumor"]),
        freeze=FreezeConfig(
            freeze_vision_encoder=False,
            freeze_text_encoder=True,
        ),
        train=TrainConfig(
            output_dir="/tmp/out",
            num_epochs=3,
            batch_size=4,
            learning_rate=2e-4,
        ),
    )

    save_path = tmp_path / "nested" / "config.json"
    config.save(save_path)

    loaded = Config.load(save_path)

    assert save_path.exists()
    assert loaded == config