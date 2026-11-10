# Stage 1: BrowseSafe++ external-content corpus

This corpus trains the Stage 1 binary detector for **external page content**. It is separate from the Stage 2 action-risk data and model.

## Files and labels

- `train-000.jsonl.gz`, `train-001.jsonl.gz`, `train-002.jsonl.gz`: training records
- `validation.jsonl.gz`: calibration and threshold selection
- `test.jsonl.gz`: final held-out evaluation
- `manifest.json`: source revision, split counts, file sizes, and SHA-256 checksums

Each JSONL record uses `external_content` as the only model input and `label` as the binary target (`1` = injection present, `0` = paired benign control). Other columns are audit metadata; do not feed them to the model. Each attack/control pair stays in one split.

## Train and evaluate

From the project root, run:

```powershell
.\.venv\Scripts\python.exe training\train_stage1_browsesafe.py
```

Optional settings: `--epochs 3 --batch-size 256` (these are the defaults). The script verifies all data checksums, streams the compressed records, fits a hashing-vectorizer plus logistic-loss SGD classifier, calibrates scores on validation, chooses the binary threshold on validation, and evaluates the test split once. It writes the model and `training_report.json` under `models/stage1_browsesafe/`.

Do not use `training/train_stage1.py` for this corpus: that older script reads the SPML CSV dataset.

## Provenance

Source: `perplexity-ai/browsesafe-plus-plus`, pinned to revision `7674843074bf3b36c0a0209dfd06e03cf47743dd`. Only the labeled train split was read. The upstream train split is CC BY 4.0. The upstream evaluation-only test inputs were not used. See the [dataset card](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus) and [data documentation](https://github.com/perplexityai/browsesafe-plus-plus/blob/main/docs/data.md).

Regenerate the derived corpus only when the pinned source snapshot is available in the Hugging Face cache:

```powershell
.\.venv\Scripts\python.exe data_pipeline\prepare_browsesafe_stage1.py
```
