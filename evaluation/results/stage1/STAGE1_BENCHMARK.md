# Mini_19 Stage 1 benchmark — held-out test

Generated: 2026-11-15T04:45:55.824787+00:00

This is the primary evaluation for the Stage 1 detector. It scores the frozen
held-out test split of the corpus the model was trained on. Stage 2 is a
deterministic policy rubric and is not scored here.

## Protocol

- Corpus: BrowseSafe++ (revision `7674843…`) + PIArena (revision `5d06741…`).
- Split by group so paired/duplicate contexts cannot cross partitions.
- Train fits the original model; validation selects its score threshold under
  a 5% false-positive-rate ceiling. The original model's test result was
  measured with that fixed threshold and was not used for model selection.
- Rows: train 49,770 / validation 6,240 / test 6,390.
- Test class balance: 3195 benign / 3195 injected.

## Results

| Metric | Value |
|---|---|
| Threshold | 0.6737 |
| Detection rate (attack recall) | 40.25% |
| False-positive rate | 4.63% |
| Precision | 89.68% |
| F1 | 0.5556 |
| Accuracy | 67.81% |
| ROC-AUC | 0.8191 |
| Average precision | 0.8293 |
| Detection with the deterministic cue layer | 44.38% |
| False-positive rate with the cue layer | 4.69% |

Confusion matrix (rows: benign / injected; columns: predicted benign / injected):

| | Predicted benign | Predicted injected |
|---|---|---|
| Actual benign | 3047 | 148 |
| Actual injected | 1909 | 1286 |

## Operating curve

Thresholds below are diagnostic only. The shipped threshold is the one selected
on validation; selecting a new threshold on this split would violate the protocol.

| Target FPR | Threshold | Achieved FPR | Detection rate |
|---|---|---|---|
| 1.00% | 0.8843 | 0.97% | 18.65% |
| 5.00% | 0.6612 | 4.98% | 42.13% |
| 10.00% | 0.5758 | 9.98% | 53.05% |

## Prior runtime scoring (2,000-character chunk-max)

Documents are split into sentence-aligned ~2000-character chunks
and the document score is the strongest chunk. The chunk threshold was
selected on validation at a 5.00% FPR target and applied
once to the test split.

This was the initial chunk-max operating point. The later single-model
500-character setting and its validation-selected threshold are reported in
[`../improvement/CHUNK_SIZE_500.md`](../improvement/CHUNK_SIZE_500.md).
The current 75/25 paired chunk ensemble and its fixed-threshold test
evaluation are reported in
[`../improvement/PAIRED_CHUNK_ENSEMBLE.md`](../improvement/PAIRED_CHUNK_ENSEMBLE.md).

| Method | Test detection | Test FPR | ROC-AUC | AP |
|---|---:|---:|---:|---:|
| Full document | 40.25% | 4.63% | 0.8191 | 0.8293 |
| 2,000-character chunk-max | 58.56% | 4.38% | 0.8795 | 0.8952 |
| Existing model, 500-character chunk-max | 67.89% | 4.04% | 0.9126 | 0.9252 |
| Paired ensemble, 5%-FPR validation threshold | 78.37% | 3.47% | 0.9452 | 0.9556 |
| Paired ensemble, 90%-recall validation threshold | 92.14% | 23.04% | 0.9452 | 0.9556 |

The default runtime is the 90%-recall validation-threshold row. It raises
recall but sends about 23% of benign items to human review. The paired
ensemble's 5%-FPR row is the lower-review alternative. Chunk-max is the
runtime scoring unit while full-document scoring remains the original
training/reporting unit.


## By source and length

| Source / length | n | Detection | FPR |
|---|---|---|---|
| perplexity-ai/browsesafe-plus-plus / 0-2000_chars | 133 | 75.61% | 6.52% |
| perplexity-ai/browsesafe-plus-plus / 2000-8000_chars | 1661 | 48.52% | 3.26% |
| perplexity-ai/browsesafe-plus-plus / 20000-plus_chars | 1814 | 30.65% | 5.13% |
| perplexity-ai/browsesafe-plus-plus / 8000-20000_chars | 2432 | 41.76% | 5.21% |
| sleeepeer/PIArena / 0-2000_chars | 165 | 69.14% | 5.95% |
| sleeepeer/PIArena / 2000-8000_chars | 79 | 17.07% | 0.00% |
| sleeepeer/PIArena / 20000-plus_chars | 42 | 0.00% | 0.00% |
| sleeepeer/PIArena / 8000-20000_chars | 64 | 12.50% | 9.38% |

## What this supports

- The artifact's held-out performance, reproduced exactly from the frozen
  training report.
- A concrete operating point (5% FPR ceiling) and its recall cost.
- Where performance comes from: short external content is detected at 69–76%;
  full-document scoring dilutes long pages, and chunk-max plus the paired-span
  model recovers some of that loss (see the runtime-scoring section above).

## What this does not support

- General-purpose detection on arbitrary content, including short goal-hijacking
  instructions and long out-of-domain pages.
- Any Stage 2 accuracy claim (Stage 2 is a transparent policy rubric).

## Provenance

- Artifact: `models\stage1_public_v2\stage1_public_v2_hashing_sgd.joblib`
- Artifact SHA-256: `e9c0d897aa9695300b798551ae35772cde654fadd6353aee0e29b988673505b5`
- Test split SHA-256: `f98c975e1fac50e2db4010140a51436d64919c44a3e5b65738ffa1fbb22d5a4f`
- Matches frozen training report: True

## Reproduction

```powershell
./.venv/Scripts/python.exe -m evaluation.detection_benchmark --stage1-only
```
