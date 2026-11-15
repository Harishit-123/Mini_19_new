# Chunk-level scoring experiment

Documents are split into sentence-aligned ~2000-character chunks; the
document score is the maximum chunk score. The threshold is selected on the
validation split at a 5% FPR target and applied once to the test split.

| Method | Test recall | Test FPR | ROC-AUC | AP |
|---|---|---|---|---|
| Full document (shipped threshold) | 40.25% | 4.63% | 0.8191 | 0.8293 |
| Chunk-max (2000 chars) | 58.56% | 4.38% | 0.8795 | 0.8952 |

Test operating curve for chunk-max:

| Target FPR | Threshold | Achieved FPR | Recall |
|---|---|---|---|
| 1.00% | 0.9820 | 0.97% | 41.28% |
| 5.00% | 0.9082 | 4.85% | 60.22% |
| 10.00% | 0.8422 | 9.98% | 69.05% |
| 20.00% | 0.7438 | 20.00% | 78.97% |

The threshold above is the validation-selected 5% FPR point, not a test-set tune.

## BIPIA check

Chunk-max does **not** rescue the BIPIA failure: AUC 0.5369 (vs 0.5329 for the
full document), recall 5.06% at a 5% FPR. The BIPIA misses are a model/domain
limitation (the artifact does not recognize short goal-hijacking instructions),
not a document-dilution problem.
