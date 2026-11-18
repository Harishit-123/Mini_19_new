# Stage 1 runtime chunk-size improvement

> Historical single-model result. The current runtime uses the 75/25 paired
> chunk ensemble documented in
> [`PAIRED_CHUNK_ENSEMBLE.md`](./PAIRED_CHUNK_ENSEMBLE.md).

## Method

No model retraining was performed. The existing Stage 1 model now scores
sentence-aligned chunks of about 500 characters and takes the maximum chunk
score per document. The review threshold, `0.9741709232330322`, was selected
on the 6,240-row validation split to maximize attack recall subject to a 5%
false-positive-rate ceiling. The held-out test split was scored once with that
fixed setting and was not used for selection.

## Results

| Evaluation | Recall | FPR | Precision | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Validation, 500-character chunk-max | 66.31% | 5.00% | 92.99% | 0.774 | 0.8988 | 0.9092 |
| Test, 500-character chunk-max | 67.89% | 4.04% | 94.39% | 0.790 | 0.9126 | 0.9252 |
| Test, prior 2,000-character chunk-max | 58.56% | 4.38% | 93.04% | 0.719 | 0.8795 | 0.8952 |
| Test, full-document baseline | 40.25% | 4.63% | 89.68% | 0.556 | 0.8191 | 0.8293 |

The 500-character runtime setting adds 9.33 percentage points of test recall
over the prior chunk-max setting, with a lower test FPR. Its test confusion
counts are 2,169 true positives, 1,026 false negatives, 129 false positives,
and 3,066 true negatives. The complete machine-readable result is in
[`chunk_size_500_test.json`](./chunk_size_500_test.json).

## Limits

These are in-domain alert/detection metrics, not attack-prevention rates.
An alert sends content to review; it is not automatically blocked unless the
separate high-confidence cue rule matches. Test-set approval or refusal
behavior is not measured here.

The test set contains 6,040 BrowseSafe++ records and 350 PIArena records.
Recall on the PIArena portion is 45.71% (80/175), with 1.14% FPR (2/175).
The prior BIPIA diagnostic at 2,000-character chunking had only 5.06% recall
at 4.49% FPR; the BIPIA source files are not present in this workspace, so
this new chunk size has not been evaluated on BIPIA. Do not treat this
in-domain gain as evidence that the cross-domain gap is solved.

The test split SHA-256 is
`f98c975e1fac50e2db4010140a51436d64919c44a3e5b65738ffa1fbb22d5a4f`.
