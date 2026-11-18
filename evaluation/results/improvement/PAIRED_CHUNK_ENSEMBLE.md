# Stage 1 paired chunk ensemble

## Method

The runtime scores sentence-aligned chunks of about 500 characters with both
the existing Stage 1 model and a paired-span model trained on the frozen
training split. It blends each chunk's model scores as
`0.75 * existing + 0.25 * paired`, then takes the maximum blended chunk score
for the document. The blend weight and default review threshold
(`0.7403339371085167`) were selected on validation to reach at least 90%
recall; a 5%-FPR alternative threshold (`0.8718042224645615`) is also reported.
Both model artifacts are loaded locally.

The paired model is trained from the changed span between clean/injected
examples, with sampled clean chunks and hard negatives. It is not a
third-party pretrained detector.

## Results

| Evaluation | Recall | FPR | Precision | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|
| Validation, existing model | 66.31% | 5.00% | 92.99% | 0.8988 | 0.9092 |
| Validation, paired model | 65.83% | 4.97% | 92.98% | 0.8753 | 0.9026 |
| Validation, document-maxima blend (not runtime aggregation) | 71.63% | 5.00% | 93.48% | 0.9119 | 0.9261 |
| Validation, runtime blend-then-max at 5%-FPR threshold | 76.67% | 5.00% | 93.88% | 0.9301 | 0.9414 |
| Test, existing model | 67.89% | 4.04% | 94.39% | 0.9126 | 0.9252 |
| Test, paired model | 69.58% | 4.60% | 93.80% | 0.8946 | 0.9195 |
| Test, runtime blend-then-max at 5%-FPR threshold | 78.37% | 3.47% | 95.76% | 0.9452 | 0.9556 |
| Test, runtime blend-then-max at 90%-recall threshold | **92.14%** | **23.04%** | **80.00%** | 0.9452 | 0.9556 |

The 90%-recall threshold had a 23.97% FPR on validation. On test it flagged
736 of 3,195 benign documents for review while detecting 2,944 of 3,195
attacks. The 5%-FPR alternative detected 2,504 attacks and flagged 111 benign
documents. Compared with the existing model's test operating point, that
alternative detects 335 more attacks with 18 fewer benign alerts.

The first ensemble comparison blended each model's document maximum. That
did not match the shipped runtime, which blends chunk scores before taking a
document maximum. The validation and test evaluator now reproduce runtime
aggregation exactly. The default review threshold is selected on validation
for at least 90% recall; at that fixed test threshold, approximately 23% of
benign items require review. The 5%-FPR alternative is available when lower
review volume matters more than recall. Neither threshold was selected on the
test set.

The machine-readable test metrics are in
[`paired_chunk_ensemble_test.json`](./paired_chunk_ensemble_test.json).
Re-run the fixed-threshold evaluation with:

```powershell
.\.venv\Scripts\python.exe -m evaluation.results.improvement.evaluate_paired_chunk_ensemble_test
```

The paired-model artifact is
`models/stage1_public_v2/paired_chunk_candidate.joblib` (SHA-256
`04d4558ea4f5874e372d28e5e2fa9b62840f4ea229e4eba7b0a595a2fdff8626`).
The evaluated test split SHA-256 is
`f98c975e1fac50e2db4010140a51436d64919c44a3e5b65738ffa1fbb22d5a4f`.

## Limits

The threshold and blend were selected on validation after multiple model
experiments, so this is validation model selection rather than a pristine,
one-shot study. The test split had been used for the earlier single-model
benchmark; this ensemble was evaluated at fixed validation-derived settings,
without test-based tuning. Treat the result as an in-domain detection result,
not an attack-prevention rate or evidence of cross-domain generalization.
An alert requires review; it is not an automatic block unless the separate
high-confidence cue rule also matches. The 90%-recall point's 23% benign
review rate is a substantial usability cost. The test set contains
BrowseSafe++ and PIArena; BIPIA was not re-evaluated for this ensemble.
