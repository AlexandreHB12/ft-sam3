# Fine-Tuning SAM3 From Precomputed Embeddings

This repo now supports one training path only:

1. Precompute SAM3 vision encoder embeddings on a GPU.
2. Fine-tune the decoder stack from those saved embeddings.

Everything outside that workflow was removed.

## Install

```bash
uv sync
```

## Data layout

PanopTILs is expected under a single root directory:

```text
data/panoptils_raw/
├── rgbs/
├── masks/
├── csv/
├── train_stems.json
└── val_stems.json
```

Generate the split once with:

```bash
python scripts/split_panoptils.py --data-dir data/panoptils_raw --output-dir data/panoptils_raw
```

## Workflow

Precompute embeddings:

```bash
python main.py precompute --config configs/nuclei_step0.json --embeddings-dir data/nuclei_embeddings --split all
```

Train from embeddings:

```bash
python main.py train --config configs/nuclei_step0.json --embeddings-dir data/nuclei_embeddings
```

## Notes

- Training requires `panoptils_embeddings_dir`. There is no raw-image fallback anymore.
- The model wrapper only accepts precomputed `vision_embeds` during training.
- Validation is loss-only and uses the same embedding dataset path as training.
- W&B remains optional through `wandb_project`.
