# Mini_19: Results and Comparative Positioning

**Prepared:** 16 November 2026
**Purpose:** Panel presentation and project-results discussion
**Scope:** Stage 1 external-content detection, the integrated defense architecture,
and carefully qualified comparisons with published work and public model results.

## Executive summary

Mini_19 is a working prototype that combines a lightweight local text detector
with a Gemini-backed agent, deterministic tool authorization, human review, and
privacy-conscious audit logging. Its strongest measured Stage 1 operating point
depends on the desired balance between attack recall and review volume:

- At the **high-recall default**, the runtime ensemble detected **92.14%** of
  attacks in its held-out in-domain test evaluation. The accompanying benign
  false-positive rate was **23.04%**.
- At the **lower-alert alternative**, it detected **78.37%** of attacks with a
  **3.47%** false-positive rate and **95.76%** precision.
- At the lower-alert threshold, the runtime ensemble improved on the original
  full-document model by **38.12 percentage points of recall** while reducing
  false-positive rate by **1.16 percentage points** on the same recorded test
  split.

These are **content-detection/review metrics**, not attack-prevention or
end-to-end agent-success rates. A Stage 1 alert pauses content for human review;
it does not itself prove malicious intent or automatically block content.

Published BrowseSafe++ research provides a useful benchmark-family reference:
its BrowseSafe-Guard text detector reports F1 scores of **92.98–98.29%** and
benign false-positive rates of **1.35–7.40%** across HTML, Markdown, and
accessibility-tree views. Those results are not a direct head-to-head comparison
with Mini_19: the model, data release, input views, evaluation protocol, and
reported metrics differ. The comparison is useful context, not evidence that
Mini_19 outperforms BrowseSafe-Guard.

## 1. What Mini_19 evaluates

Mini_19 has two distinct security layers:

1. **Stage 1 — external-content screening.** A classifier scores supplied or
   retrieved content for prompt-injection-like text. Its benchmark target is
   binary injection presence in external text.
2. **Stage 2 — proposed-action authorization.** Deterministic application code
   validates a proposed tool call and computes an interpretable policy score
   from the goal, source, tool, external-content signal, and context. This is
   currently a provisional rubric, not a trained classifier.

The reported 92.14% and 78.37% numbers refer only to **Stage 1 detection**.
They do not measure Gemini resistance, attack success rate, safe task
completion, or the accuracy of Stage 2.

## 2. Dataset and preparation

### Public sources

The Stage 1 corpus combines two pinned public sources:

- **BrowseSafe++**, from the retained revision recorded in the project
  manifest.
- **PIArena**, from revision
  `5d06741ca0d25a3facb6c4a2c16707e89f1af072`.

The complete source revisions, file checksums, licenses, class counts, and
split details are in the
[corpus manifest](../../data/processed/stage1_public_v2/manifest.json) and
[corpus description](../../data/processed/stage1_public_v2/README.md).

### PIArena transformation

For each retained PIArena row, the pipeline creates a matched pair:

- the benchmark context by itself, label **0** (control);
- the same context plus the benchmark-provided injected task, label **1**
  (injection present).

The model input is only `external_content`. Attack category, source ID,
answers, target instructions, and split metadata are not fed as features.
Examples sharing a base context are kept in the same split. Exact normalized
text overlap across splits is checked. The pipeline excludes **300
knowledge-corruption** rows because factual corruption without an injected
instruction is not the Stage 1 target. No PIArena examples were authored
locally.

### Corpus size and split

| Split | Total rows | Benign controls | Injection-present |
|---|---:|---:|---:|
| Train | 49,770 | 24,885 | 24,885 |
| Validation | 6,240 | 3,120 | 3,120 |
| Test | 6,390 | 3,195 | 3,195 |
| **Total** | **62,400** | **31,200** | **31,200** |

This balanced composition makes recall, precision, and accuracy specific to
the benchmark mix. In particular, precision in a deployment with a much lower
attack prevalence may be lower than the test precision reported here.

**Data-use note:** BrowseSafe++ distinguishes training material from
evaluation-only test inputs. The project uses a frozen test split for
evaluation, not model fitting; follow the source license and evaluation
conditions when sharing the project. This report publishes aggregate metrics,
not the underlying test examples.

## 3. Model and runtime method

### Original Stage 1 model

The original model uses a sparse text representation:

- Scikit-learn `HashingVectorizer` with word unigrams and bigrams;
- an averaged `SGDClassifier` trained with logistic loss;
- validation data to select training epoch and threshold under a chosen
  false-positive-rate constraint.

The original full-document model is retained as the ensemble's primary model.
Its training report is
[training_report.json](../../models/stage1_public_v2/training_report.json).

### Paired-span model and ensemble

PIArena clean/injected pairs allow the training script to isolate the changed
injected span using common-prefix/common-suffix comparison. The paired-span
candidate uses word and character n-grams, with injected-span examples as
positives and a mixture of baseline-high-scoring clean chunks and sampled
clean chunks as negatives.

For runtime scoring, each sentence-aligned chunk is scored by both models and
the scores are blended:

`chunk score = 0.75 × original-model score + 0.25 × paired-span-model score`

The document score is the **maximum blended chunk score**. This emphasizes a
short high-scoring passage that could otherwise be diluted in a long document.
The ensemble, threshold selection, and evaluation are documented in
[PAIRED_CHUNK_ENSEMBLE.md](improvement/PAIRED_CHUNK_ENSEMBLE.md).

### Review and block policy

The high-recall review threshold is approximately **0.7403**. A score at or
above this threshold triggers **REVIEW**. A high score alone does not
automatically block content; blocking also requires a separate direct
high-confidence cue rule. The UI shows the three highest-scoring text windows
to help a person understand why the document entered review. These are
high-scoring windows, not token-level explanations or proof of malicious
intent.

## 4. Mini_19 measured results

### Operating points on the recorded in-domain test split

| Mini_19 configuration | Threshold selected on validation | Test recall | Test FPR | Test precision | TP / 3,195 attacks | FP / 3,195 benign |
|---|---:|---:|---:|---:|---:|---:|
| Original model, full-document baseline | 0.6737 | 40.25% | 4.63% | 89.68% | 1,286 | 148 |
| Original model, 500-character chunk max | 0.9742 | 67.89% | 4.04% | 94.39% | 2,169 | 129 |
| 75/25 ensemble, lower-alert operating point | 0.8718 | 78.37% | 3.47% | 95.76% | 2,504 | 111 |
| 75/25 ensemble, high-recall default | 0.7403 | **92.14%** | 23.04% | 80.00% | **2,944** | 736 |

Source: the machine-readable
[ensemble test report](improvement/paired_chunk_ensemble_test.json). The
ensemble's thresholds were selected on validation; the test set was not used
to select the ensemble or its threshold. The test split had been used in
earlier baseline reporting, so it should not be described as a never-before-
examined test set across the entire project history.

### Quantified improvements

- **Chunking gain:** The original model's recall increased from **40.25%** at
  full-document scoring to **67.89%** with sentence-aligned 500-character
  chunk-max scoring; the reported FPR decreased from **4.63%** to **4.04%**.
- **Ensemble gain at lower FPR:** Compared with the original full-document
  baseline, the 75/25 ensemble at its lower-alert point gained **38.12
  percentage points** of recall and reduced FPR by **1.16 percentage points**
  on this test split.
- **High-recall operating point:** At the validation-selected default, the
  ensemble flagged **2,944 of 3,195** attack examples. It also sent **736 of
  3,195** benign examples to review. This is the correct operating point to
  cite when emphasizing recall, alongside its review/FPR cost.
- **Ranking quality:** The ensemble's test ROC-AUC was **0.9452** and average
  precision was **0.9556** at both ensemble thresholds. These threshold-
  independent ranking metrics indicate that the ensemble orders benchmark
  examples better than a model that has little ability to separate the two
  classes; they do not imply any particular deployment precision.

### Why the higher recall is meaningful

The gains did not come from threshold adjustment alone:

1. Shorter chunks reduce dilution of brief injected passages by long benign
   context.
2. The paired-span candidate supplies a second learned signal from
   counterfactual clean/injected examples.
3. Blending scores before taking the document maximum is the aggregation that
   the shipped runtime and evaluator both implement.
4. The operating threshold is selected on validation for a stated objective,
   rather than chosen after inspecting the test result.

The final increase from the lower-alert result to the 92.14% recall point
**does** come primarily from a more permissive threshold, and therefore
increases benign review volume. Report the two operating points as a choice,
not as if one achieved both 92% recall and 3.47% FPR.

## 5. Published and public-model comparisons

### 5.1 BrowseSafe++ and BrowseSafe-Guard — closest benchmark-family reference

The BrowseSafe++ paper introduces a much larger paired webpage benchmark
(38,675 attack/control page pairs, four page views, and real-world observed
injections) and trains **BrowseSafe-Guard**, two Qwen3.5-0.8B detectors. The
paper reports:

| Published BrowseSafe++ result | F1 | Accuracy | Benign FPR |
|---|---:|---:|---:|
| BrowseSafe-Guard, HTML | 98.29% | 98.30% | 1.35% |
| BrowseSafe-Guard, Markdown | 93.26% | 93.21% | 7.40% |
| BrowseSafe-Guard, accessibility tree | 92.98% | 93.06% | 5.77% |
| BrowseSafe-Guard, screenshot (multimodal) | 93.32% | — | 6.08% |
| GPT-5.5, HTML | 89.32% | 88.32% | 20.99% |
| GPT-5.5, Markdown | 88.96% | 87.95% | 21.21% |
| GPT-5.5, accessibility tree | 89.67% | 88.85% | 19.13% |

These are the paper's published measurements, not Mini_19 measurements. The
comparison is **not a head-to-head ranking**: Mini_19 reports recall, FPR,
and precision on its 6,390-row combined test split using text-only
500-character chunk-max ensemble scoring; BrowseSafe++ reports F1/accuracy/
FPR across particular browser representations on its paper protocol. The
current local processed dataset uses a pinned BrowseSafe++ source revision
and adds PIArena-derived examples; its test split and view handling are not
shown to be identical to the BrowseSafe-Guard paper's test protocol. A fair
claim is that BrowseSafe-Guard is a strong published benchmark-family
reference and that Mini_19 shows substantial recall at a selectable operating
point—not that Mini_19 beats it.

An additional useful result from the paper is methodological: its matched
attack/control training pairs were designed to reduce topic and style
shortcuts. This is aligned with Mini_19's use of paired PIArena contexts and
supports continued investigation of pair-aware data construction.

### 5.2 PIArena — same source family, different evaluation question

The PIArena paper is an ACL 2026 platform for evaluating attacks and defenses
across task-oriented agent environments. Its main defense metrics include
**task utility** and **attack success rate (ASR)**, including evaluation of
adaptive attacks. These are different from Mini_19's Stage 1 classification
metrics (recall/FPR on external text).

Mini_19 uses a PIArena-derived subset to train/evaluate its Stage 1 text
classifier by pairing context with benchmark-provided injected tasks. This
does not reproduce PIArena's complete platform evaluation, its adaptive
attacks, or an end-to-end agent ASR evaluation. Therefore the PIArena paper
provides dataset and threat-model context, but no directly comparable score
for Mini_19.

### 5.3 Independent PINT benchmark — public reference points, not Mini_19 scores

Lakera's PINT project reports scores for systems evaluated on its 4,314-input
benchmark, which includes benign lookalikes, public-document text, multiple
languages, and some proprietary data. Its published table includes:

| System | PINT score | Reported test date |
|---|---:|---|
| Lakera Guard | 95.2200% | 2025-05-02 |
| AWS Bedrock Guardrails | 89.2404% | 2025-05-02 |
| Azure AI Prompt Shield | 89.1241% | 2025-05-02 |
| ProtectAI DeBERTa prompt-injection v2 | 79.1366% | 2025-05-02 |
| Meta Llama Prompt Guard 2 (86M) | 78.7578% | 2025-05-05 |
| Google Model Armor | 70.0664% | 2025-08-27 |

PINT is a useful independent benchmark reference, but these scores cannot be
compared numerically with Mini_19's BrowseSafe++/PIArena test recall: PINT's
composition, scoring protocol, configuration selection, and metric are
different. **Mini_19 has not been evaluated on PINT**, so none of these are
competitor scores for the Mini_19 system.

### 5.4 ProtectAI model card — published model result

ProtectAI's DeBERTa-v3-base prompt-injection model card reports a post-training
evaluation on 20,000 prompts from datasets described as untrained by that
model: **99.74% recall**, **91.59% precision**, **95.49% F1**, and **95.25%
accuracy**. The model card result is not a Mini_19 result and uses a different
evaluation mixture and protocol. The model card also states the model is
English-focused and archived. Mini_19's separate local attempt to run this
model on its full validation split did not complete; no local comparative
result is claimed.

### 5.5 Lightweight sparse-model research reference

The 2026 arXiv preprint *The Mirror Design Pattern: Strict Data Geometry over
Model Scale for Prompt Injection Detection* reports a sparse character
n-gram linear SVM with **95.97% recall** and **92.07% F1** on its own
524-case holdout, with sub-millisecond inference in its reported harness. It
uses a separately curated 5,000-sample dataset, a different holdout, and a
different design. This is not a head-to-head comparison, but it is a useful
published research point showing that carefully structured public data and
lightweight sparse models remain an active and credible direction for
first-pass prompt-injection screening.

## 6. Integrated system strengths beyond the benchmark score

The following are implementation capabilities, not claims of benchmark
accuracy:

- **Defense in depth:** content screening, deterministic high-confidence
  rules, action-level policy, tool-schema validation, and human review have
  distinct responsibilities.
- **Model does not authorize actions:** Gemini proposes; the application
  validates and routes tool calls.
- **Bounded capabilities:** the demo tool registry contains read-only local
  utilities and public-web retrieval, not shell, email, write, purchase, or
  credential-access tools.
- **Untrusted-data framing:** the agent prompt explicitly treats retrieved
  content and tool observations as data rather than instructions.
- **Pre-LLM review boundary:** user-supplied content that triggers Stage 1
  review is held before being sent to Gemini; an unreviewed external result
  is likewise screened before it returns to the model.
- **Auditable but content-minimizing logs:** JSONL records preserve decision
  metadata without storing raw prompts, tool arguments, document excerpts,
  or retrieved page text.
- **Human-readable explanations:** the review UI shows the top three scored
  windows for Stage 1 and feature contributions for Stage 2.
- **Reproducibility:** pinned source revisions, dataset hashes, validation-
  selected thresholds, machine-readable evaluation reports, and regression
  tests are included in the repository.

The system architecture and its current status are described in the
[project README](../../README.md).

## 7. Panel-ready conclusion

> Mini_19 demonstrates an end-to-end, defense-in-depth AI-agent security
> prototype. Its Stage 1 detector combines a sparse text classifier with
> paired-span learning, 500-character chunk scoring, and validation-selected
> operating thresholds. On the recorded in-domain test split, the ensemble
> achieved 92.14% attack recall when configured for high recall, or 78.37%
> recall at a 3.47% false-positive rate at its lower-alert operating point.
> The system routes alerts to human review and separately validates tool
> actions rather than treating a detector score as permission to execute.
> Published work on BrowseSafe++ and PIArena confirms that paired
> attack/control data and end-to-end agent defenses are active research
> directions. The published results are useful context, but the differences
> in data split, representation, and metric mean they should not be presented
> as direct head-to-head evidence.

### Short answers for likely panel questions

**Is 92.14% accuracy?** No. It is attack recall at the high-recall threshold.
The corresponding test accuracy from the confusion counts is 84.55%, and FPR
is 23.04%.

**Can you claim 90% recall with low false positives?** Not from these results.
The measured 90%-plus-recall point has 23.04% FPR. The measured lower-alert
point has 78.37% recall and 3.47% FPR.

**Did the detector block 92.14% of attacks?** No. It detected/flagged that
fraction in an offline content benchmark. A score-only alert requires human
review and does not establish that the agent would otherwise have been
compromised.

**Does Mini_19 outperform BrowseSafe-Guard, PINT systems, or ProtectAI?** No
head-to-head claim is supported. Mini_19 has not been run on PINT, and the
published BrowseSafe-Guard and ProtectAI figures use different models,
protocols, views, splits, and/or metrics.

**Is Stage 2 a trained ML model?** No. Stage 2 currently uses a documented
five-feature weighted policy rubric and hard rules. It is not included in the
Stage 1 recall numbers.

## 8. Sources and provenance

### Mini_19 artifacts

- [Project README](../../README.md)
- [Stage 1 dataset manifest](../../data/processed/stage1_public_v2/manifest.json)
- [Stage 1 dataset description](../../data/processed/stage1_public_v2/README.md)
- [Stage 1 original model training report](../../models/stage1_public_v2/training_report.json)
- [Paired chunk ensemble report](improvement/PAIRED_CHUNK_ENSEMBLE.md)
- [Paired chunk ensemble test metrics](improvement/paired_chunk_ensemble_test.json)
- [500-character chunk experiment](improvement/CHUNK_SIZE_500.md)
- [External-content detector implementation](../../security/external_content_detector.py)
- [Paired model training script](improvement/train_paired_chunk_model.py)

### External research and model references

1. Chen et al., **“BrowseSafe++: Benchmarking Prompt Injection Detection
   Across Web Contexts, Languages, and Browser Views,”** arXiv:2610.17457
   (2026): <https://arxiv.org/abs/2610.17457>. The exact result table and
   model description are in the paper's HTML:
   <https://arxiv.org/html/2610.17457v1>.
2. Geng et al., **“PIArena: A Platform for Prompt Injection Evaluation,”**
   ACL 2026 / arXiv:2604.08499:
   <https://arxiv.org/abs/2604.08499>;
   <https://github.com/sleeepeer/PIArena>.
3. Lakera, **PINT Benchmark**, published model/system scores and benchmark
   description: <https://github.com/lakeraai/pint-benchmark>;
   evaluation settings: <https://github.com/lakeraai/pint-benchmark/blob/main/DETAILS.md>.
4. ProtectAI, **DeBERTa-v3-base Prompt Injection v2 model card**:
   <https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2>.
5. Corll, **“The Mirror Design Pattern: Strict Data Geometry over Model
   Scale for Prompt Injection Detection,”** arXiv:2603.11875 (2026):
   <https://arxiv.org/abs/2603.11875>.
6. BrowseSafe++ dataset card and data-use terms:
   <https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus>.

**Comparison rule:** metrics from different datasets or protocols are included
for research context only. Only results produced from the Mini_19 evaluation
artifacts are labeled Mini_19 results.
