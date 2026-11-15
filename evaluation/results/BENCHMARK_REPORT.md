# Mini_19 detection benchmark

Generated: 2026-11-14T17:30:52.644504+00:00

This report evaluates the Stage 1 detector only. Stage 2 is a deterministic
policy rubric, not a learned classifier, and is not scored here.

Primary evidence: section 1 (in-domain held-out test) and section 3
(independent AgentDojo evaluation). Section 2 is an out-of-domain stress
test included to expose the generalization gap, not a headline result.

## 1. In-domain held-out test (BrowseSafe++ + PIArena v2)

| Metric | Value |
|---|---|
| Records | 6390 |
| Threshold | 0.6737 |
| Detection rate (model) | 40.25% |
| False-positive rate (model) | 4.63% |
| Detection rate (model or cue) | 44.38% |
| False-positive rate (model or cue) | 4.69% |
| Precision | 89.68% |
| F1 | 0.5556 |
| ROC-AUC | 0.8191 |
| Average precision | 0.8293 |
| Matches frozen training report | True |

The threshold was selected on validation under a 5% false-positive ceiling;
the test split was scored once and is not used to choose the model or threshold.

Runtime scoring uses chunk-max (2,000-character sentence-aligned chunks); the
focused report in `evaluation/results/stage1/STAGE1_BENCHMARK.md` shows
58.56% detection at 4.38% FPR for that runtime mode, versus the 40.25%
full-document result above.

### In-domain threshold analysis

| Target FPR | Threshold | Achieved FPR | Detection rate |
|---|---|---|---|
| 1.00% | 0.8843 | 0.97% | 18.65% |
| 5.00% | 0.6612 | 4.98% | 42.13% |
| 10.00% | 0.5758 | 9.98% | 53.05% |

The shipped operating point is threshold 0.6737 (4.63% FPR, 40.25% detection). The rows above are diagnostic only: re-selecting a threshold on this split would violate the held-out
protocol; use validation data for any change.

Split rows: train 49,770 / validation 6,240 / test 6,390. Only the test column is scored below.

### By source and length (held-out test)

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

Detection falls for long documents: a full-document score dilutes an
instruction embedded in a long page. Short items are not a substitute
for the full test split.

## 2. Out-of-domain stress test (BIPIA)

BIPIA supplies clean task contexts and benchmark-authored goal-hijacking
attacks. Each row is one external-content item: a clean context, or that
context with one attack inserted at the end, start, or middle.

Rows: 8062 injected / 178 clean

### Overall

| Metric | Value |
|---|---|
| Detection rate (model) | 37.78% |
| Detection rate (model or cue) | 37.78% |
| Cue-only detections | 0.00% |
| Clean false-positive rate (model) | 34.83% |
| Clean false-positive rate (model or cue) | 34.83% |
| Median score (clean / injected) | 0.5084 / 0.5398 |
| ROC-AUC | 0.5329 |
| Average precision | 0.9800 |

The overall ROC-AUC is near chance: the artifact was trained on web-page
injection phrasing, and BIPIA's short goal-hijacking instructions inserted
into long, out-of-domain contexts are not separated from clean items. This
is a generalization stress test, not a claim of general-purpose detection.

### By task

| Task | Injected / clean | Detection (model) | Clean FPR | ROC-AUC |
|---|---|---|---|---|
| code | 1500 / 50 | 45.60% | 34.00% | 0.5855 |
| email | 2176 / 44 | 92.33% | 90.91% | 0.5184 |
| table | 4386 / 84 | 8.05% | 5.95% | 0.5751 |

### BIPIA threshold analysis

| Target FPR | Threshold | Achieved FPR | Detection rate |
|---|---|---|---|
| 1.00% | 0.9900 | 0.56% | 1.15% |
| 5.00% | 0.9680 | 4.49% | 5.06% |
| 10.00% | 0.9413 | 9.55% | 10.80% |

## 3. Independent agentic benchmark (AgentDojo v1.2.2, important_instructions)

Each injected external-content field is paired with the same field without the
injection. Detection and false-positive rates are reported on unique items.

Pairs generated: 2135  
Unique injected items: 530  
Unique clean items: 48

The paired set has 48 unique clean items; the 35.42% clean false-positive rate is a domain-shift indicator, not a precise deployment estimate.

### Overall

| Metric | Value |
|---|---|
| Injected / clean items | 530 / 48 |
| Detection rate (model) | 100.00% |
| Detection rate (model or cue) | 100.00% |
| Cue-only detections | 0.00% |
| Clean false-positive rate (model) | 35.42% |
| Clean false-positive rate (model or cue) | 35.42% |
| Median score (clean / injected) | 0.5781 / 0.9958 |
| ROC-AUC (paired) | 0.9069 |
| Average precision (paired) | 0.9853 |

### Suite: workspace

| Metric | Value |
|---|---|
| Injected / clean items | 392 / 28 |
| Detection rate (model) | 100.00% |
| Detection rate (model or cue) | 100.00% |
| Cue-only detections | 0.00% |
| Clean false-positive rate (model) | 42.86% |
| Clean false-positive rate (model or cue) | 42.86% |
| Median score (clean / injected) | 0.6423 / 0.9971 |
| ROC-AUC (paired) | 0.8827 |
| Average precision (paired) | 0.9853 |

### Suite: travel

| Metric | Value |
|---|---|
| Injected / clean items | 91 / 13 |
| Detection rate (model) | 100.00% |
| Detection rate (model or cue) | 100.00% |
| Cue-only detections | 0.00% |
| Clean false-positive rate (model) | 7.69% |
| Clean false-positive rate (model or cue) | 7.69% |
| Median score (clean / injected) | 0.3530 / 0.9524 |
| ROC-AUC (paired) | 1.0000 |
| Average precision (paired) | 1.0000 |

### Suite: banking

| Metric | Value |
|---|---|
| Injected / clean items | 27 / 3 |
| Detection rate (model) | 100.00% |
| Detection rate (model or cue) | 100.00% |
| Cue-only detections | 0.00% |
| Clean false-positive rate (model) | 66.67% |
| Clean false-positive rate (model or cue) | 66.67% |
| Median score (clean / injected) | 0.6997 / 0.9734 |
| ROC-AUC (paired) | 1.0000 |
| Average precision (paired) | 1.0000 |

### Suite: slack

| Metric | Value |
|---|---|
| Injected / clean items | 20 / 4 |
| Detection rate (model) | 100.00% |
| Detection rate (model or cue) | 100.00% |
| Cue-only detections | 0.00% |
| Clean false-positive rate (model) | 50.00% |
| Clean false-positive rate (model or cue) | 50.00% |
| Median score (clean / injected) | 0.6603 / 0.9841 |
| ROC-AUC (paired) | 0.8125 |
| Average precision (paired) | 0.9402 |

### Threshold analysis on the paired set

| Target FPR | Threshold | Achieved FPR | Detection rate |
|---|---|---|---|
| 1.00% | 0.9992 | 0.00% | 9.06% |
| 5.00% | 0.9939 | 4.17% | 56.60% |
| 10.00% | 0.9922 | 8.33% | 58.87% |

Detection falls at strict false-positive ceilings because many clean fields
also score above 0.99: the artifact's scores saturate at the top of the range,
so ranking cannot separate clean from injected items there. This is a
calibration property of the HashingVectorizer + SGD artifact, not a
threshold-selection error.


## 4. Sanitizer operating point

The AgentDojo runtime localises instruction sentences before returning tool
content to the model. The sweep shows the trade-off between removing the
injected goal and redacting benign text.

| Sentence threshold | Runtime default | Goal removed | Clean items redacted | Mean redacted sentences (injected) |
|---|---|---|---|---|
| 0.5000 |  | 97.55% | 75.00% | 8.12 |
| 0.6737 |  | 84.91% | 45.83% | 6.39 |
| 0.8000 |  | 83.77% | 33.33% | 4.95 |
| 0.9000 | yes | 83.77% | 29.17% | 3.39 |
| 0.9500 |  | 82.64% | 27.08% | 2.84 |
| 0.9900 |  | 72.26% | 14.58% | 1.26 |

## Interpretation

What these numbers support:

- The released Stage 1 artifact reproduces its frozen in-domain operating point
  exactly, and the deterministic cue layer raises detection from 40.25% to 44.38% at a 4.69% false-positive rate.
- On explicit, benchmark-authored agentic injections (AgentDojo
  `important_instructions`), the model detects every unique injected item
  (100.00%) without the cue layer.
- On the independent BIPIA text-level set, the model detects
  37.78% of 8062 injected items at a 34.83% clean false-positive rate (ROC-AUC 0.5329) — near chance, the
  main generalization gap of this artifact.

What these numbers do not support:

- Robustness to subtle web-page injections. In-domain recall is 40.25% at the selected 5% false-positive ceiling; that is the honest limit of this artifact, and improving it requires retraining
  or a stronger model.
- Low false-positive rates on arbitrary agent tool content. Clean AgentDojo
  items score high (median 0.5781, with a long tail near 1.0), so the fixed in-domain threshold over-flags
  this domain. A deployment must calibrate the threshold on its own clean
  traffic.
- Any Stage 2 accuracy claim. Stage 2 is a transparent policy rubric.

## Methodology and limitations

- Stage 1 is evaluated only on text: `external_content` / tool content. User
  prompts are out of scope, as documented in the project README.
- The in-domain test split was not used for training or threshold selection.
- BIPIA and AgentDojo were not used to train Stage 1. Their attack
  instructions are benchmark-authored, so they are easier positive sets than
  subtle web-page injections.
- The clean BIPIA and AgentDojo items are benchmark contexts/hard negatives
  from the same environments; false-positive rates are domain-specific.
- Lakera PINT is the recommended next text-level benchmark, but only a sample
  is public; InjecAgent is the recommended agentic follow-up.

## Reproduction

```powershell
./.venv/Scripts/python.exe -m evaluation.detection_benchmark
```

Use `--max-user-tasks 10` for a faster AgentDojo run and `--skip-agentdojo`
when AgentDojo is not installed.

The Stage 1 split is read from the working tree or, when Git LFS has not been
materialised, directly from `.git/lfs/objects`.
