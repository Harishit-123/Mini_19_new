# Public detector comparison — same held-out test split

Rows: 1500 (750 benign / 750 injected).

Transformer detectors see at most 512 tokens; Mini_19 is shown on the full
document and on the same visible prefix. Thresholds are selected on this
split's clean items to draw the curve (comparison protocol only).

| Detector | Input | ROC-AUC | AP | Recall@1% FPR | Recall@5% FPR | Recall@10% FPR | FPR@5% |
|---|---|---|---|---|---|---|---|
| Mini_19 (full document) | full document | 0.8127 | 0.8222 | 16.53% | 37.47% | 51.60% | 4.93% |
| Mini_19 (chunk-max, runtime) | full document, 2,000-char chunks | 0.8751 | 0.8923 | 41.07% | 56.67% | 68.80% | 4.93% |
| protectai DeBERTa-v3-base v2 | first 512 tokens | 0.5377 | 0.5521 | 2.40% | 10.67% | 15.33% | 4.93% |
| Mini_19 (same visible prefix) | first 512 tokens (protectai DeBERTa-v3-base v2 tokenizer) | 0.6012 | 0.6518 | 11.20% | 20.53% | 26.93% | 4.93% |
| fmops DistilBERT injection | first 512 tokens | 0.5441 | 0.5316 | 0.53% | 6.40% | 12.67% | 4.93% |
| Mini_19 (same visible prefix) | first 512 tokens (fmops DistilBERT injection tokenizer) | 0.5972 | 0.6473 | 11.60% | 19.73% | 27.20% | 4.93% |

## Notes

- **Finding:** at the same 5% FPR, Mini_19 detects 37.5% of attacks (full document)
  or **56.7% with the runtime chunk-max** versus 10.7% (protectai DeBERTa v2) and
  6.4% (fmops DistilBERT). The advantage persists when both models see only the
  same 512-token prefix (Mini_19 20.5% / 19.7%), so it is not solely a
  full-document effect.
- Both baselines are trained for user-prompt injection detection, not web-page
  external content; this comparison measures domain fit on this corpus, not a
  universal detector ranking.
- The comparison uses a 1,500-item stratified sample (750/750) because CPU
  inference on the full 6,390 at 512 tokens would take hours. The full Mini_19
  result remains 40.25% recall at 4.63% FPR on all 6,390 items.
- Mini_19 above uses full-document scoring. The runtime now uses chunk-max,
  which raises the full 6,390-item result to **58.56% at 4.38% FPR** (see
  `evaluation/results/stage1/STAGE1_BENCHMARK.md`); the public baselines were
  scored on the same rows but are not chunked.
- Llama Prompt Guard 2 is gated and was not run without an HF token.
- Long documents are truncated for the transformer detectors; the full-document
  Mini_19 row is not directly comparable to the 512-token rows.
