# AgentDojo detector comparison

530 unique injected / 48 unique clean items from AgentDojo v1.2.2 `important_instructions`.

## Matched operating point (5% FPR)

| Detector | Recall@5% FPR | FPR@5% FPR | ROC-AUC | AP |
|---|---|---|---|---|
| Mini_19 (full document) | 56.60% | 4.17% | 0.9069 | 0.9853 |
| protectai DeBERTa-v3-base v2 | 17.55% | 4.17% | 0.9025 | 0.9836 |

## Natural threshold (not directly comparable across detectors)

| Detector | Threshold | Recall | FPR |
|---|---|---|---|
| Mini_19 (full document) | 0.6737 | 100.00% | 35.42% |
| protectai DeBERTa-v3-base v2 | 0.5000 | 34.15% | 8.33% |

Mini_19's 100% detection is at its 0.6737 threshold with a 35.42% clean
false-positive rate. At a matched 5% FPR the fair comparison is 56.60% vs
17.55%. The clean sample is only 48 items, so the FPR column is coarse.

Mini_19 here uses full-document scoring; the runtime now uses chunk-max. The
chunk-max result was measured on the in-domain test split, not on AgentDojo.
