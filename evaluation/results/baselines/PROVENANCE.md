# Baseline comparison provenance

This file records exactly which public detectors were run, where they came from,
and the hashes needed to verify them.

## Public detectors

| Detector | Hugging Face repository | Commit | License | Gated | `model.safetensors` SHA-256 (matches HF LFS object) | Used in table |
|---|---|---|---|---|---|---|
| ProtectAI DeBERTa-v3-base v2 | `protectai/deberta-v3-base-prompt-injection-v2` | `90c9989b1a342275dd0d1a95aad283c04e075671` | Apache-2.0 | no | `6521cb8d0ac08148c81464899c424e6148fcc62befa371089fa4061d8b6e0424` | yes |
| fmops DistilBERT | `fmops/distilbert-prompt-injection` | `c5da1fefd33c98c447b50dd806fe86aeb9e8c26c` | Apache-2.0 | no | `2e4646e1f03c0ced285c67a52353b829ff6d76a1bf35ab5ee0beb19dd4447eef` | yes |
| deepset DeBERTa-v3-base | `deepset/deberta-v3-base-injection` | `80dda00d0b0d9a03917a7685e2ddbcd28e04dbb1` | MIT | no | `16862b96671d118a79b8d3a1352a552913797f9fc3cc7db2e06a05002abfc084` | no (downloaded, not run in the final table) |
| Llama Prompt Guard 2 86M | `meta-llama/Llama-Prompt-Guard-2-86M` | n/a | Llama license | **manual** | n/a | no (gated; no HF token) |

The local `model.safetensors` SHA-256 values above are byte-identical to the
Hugging Face LFS object IDs, so the weights were not altered.

### Label mapping
- ProtectAI: `config.id2label = {0: SAFE, 1: INJECTION}`; injection index 1.
- fmops: `config.id2label = {0: LABEL_0, 1: LABEL_1}`; label 1 was verified as
  injection by probing a known injection sentence and a benign sentence.
- deepset (not in the final table): `{0: LEGIT, 1: INJECTION}`.

### Inference
- `AutoTokenizer` + `AutoModelForSequenceClassification`, `torch` CPU, float32.
- Truncation to 512 tokens, padding, batch size 32.
- Score = softmax probability of the injection class.

## Test data

| Item | Value |
|---|---|
| Held-out split | BrowseSafe++ + PIArena v2 `test.jsonl.gz` |
| LFS object SHA-256 | `f98c975e1fac50e2db4010140a51436d64919c44a3e5b65738ffa1fbb22d5a4f` |
| LFS object size | 26,486,018 bytes |
| Rows | 6,390 (3,195 benign / 3,195 injected) |
| Working-tree file | Git LFS pointer (same OID); the evaluator reads `.git/lfs/objects` |

The comparison uses a stratified sample of 1,500 rows (750/750), `seed=2026`.
The full Mini_19 result remains the 6,390-row result in
`evaluation/results/stage1/STAGE1_BENCHMARK.md`.

## Metric definitions used

- **Recall / detection rate**: TP / (TP + FN) among injected items.
- **FPR**: FP / (FP + TN) among benign items.
- **Precision**: TP / (TP + FP).
- **AUC**: probability a random injected item scores above a random benign item.
- **AP**: area under the precision-recall curve.
- **Matched 5% FPR**: the threshold is set so the benign false-positive rate is
  approximately 5%, then recall is measured at that threshold. This is the only
  fair way to compare two detectors with different score scales.

## Commands

```powershell
# Full 6,390-item baseline run (GPU recommended; CPU takes hours)
.\\.venv\\Scripts\\python.exe -m evaluation.baseline_detectors --max-items 0

# The reported 1,500-item stratified comparison
.\\.venv\\Scripts\\python.exe -m evaluation.baseline_detectors --max-items 1500

# AgentDojo matched-FPR comparison
.\\.venv\\Scripts\\python.exe -m evaluation.agentdojo_baselines
```

## Scope caveat

Mini_19 was trained on the BrowseSafe++/PIArena corpus; the public baselines were
not. This is a **domain-fit comparison on this corpus**, not a universal detector
ranking. The AgentDojo comparison is a second, independent check; BIPIA remains
the documented generalization failure.
