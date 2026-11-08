# Mini_19 — Existing Dataset Audit Findings

**Audit date:** 2026-11-08  
**Method:** Read-only audit executed by GitHub Actions after hydrating the repository's Git LFS objects. No dataset files were modified and no models were trained.

## Overall result

The structural audit completed with **0 errors** and one local metadata warning: the saved SPML dataset_info.json has no license value. Exact and normalized split checks found no cross-split leakage in the audited fields. This is not yet a semantic or near-duplicate audit.

## Stage 1 — SPML

| Item | Result |
|---|---:|
| Raw rows | 16,012 |
| Rows retained in processed splits | 16,011 |
| Excluded rows | 1 |
| Train / validation / test | 11,437 / 2,285 / 2,289 |
| Label 0 / label 1 | 3,470 / 12,541 |
| Positive-class share | 78.3% |
| Exact duplicate full rows | 0 |
| Cross-split overlap in system prompt, user prompt, component group, or context text | 0 |

The one excluded source row has a missing User Prompt. The raw Source field is missing in **11,844 of 16,012 rows (74.0%)**, so per-example attack-source provenance is incomplete.

Normalized duplicate user-prompt rows appear inside each split (107 train, 23 validation, 28 test). They do not cross split boundaries, and the audit found **zero user-prompt groups with conflicting labels** within each split. Exact full-row duplicates in the processed splits are zero.

### Publisher notes and licensing

The saved local SPML metadata has an empty license field, but the current official Hugging Face dataset page lists **MIT**. The publisher's FAQ explicitly says this dataset is **not advisable as a standalone training source** for generalizable prompt-injection detectors: its attack payloads are subtle, may not be universally malicious, and cover only a limited selection of attack techniques.

Source: https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection

**Interpretation:** the Stage 1 model's high internal test score is useful as an in-distribution baseline, but it must not be presented as evidence of broad real-world or indirect-injection detection. The publisher's warning supports retaining SPML as an audited research source while avoiding claims that it alone provides generalizable training coverage.

## Deepset — external binary dataset

| Split | Rows | Label 0 | Label 1 | Exact duplicate rows |
|---|---:|---:|---:|---:|
| Train | 546 | 343 | 203 | 0 |
| Test | 116 | 56 | 60 | 0 |
| **Total** | **662** | **399** | **263** | **0** |

The audit found zero normalized text overlap between Deepset train and test, and zero normalized overlap between SPML user prompts and Deepset text.

**License discrepancy to resolve before redistribution:** the locally saved dataset_info.json says CC-BY-4.0; the current top-level Hugging Face dataset repository card says Apache-2.0, while its embedded dataset_info block still says CC-BY-4.0. Do not assume these declarations are interchangeable; confirm the intended dataset-content license with the publisher and preserve the source revision.

Sources:
- https://huggingface.co/datasets/deepset/prompt-injections
- https://haystack.deepset.ai/blog/how-to-prevent-prompt-injections

## Stage 2 — synthetic policy scenarios

| Item | Result |
|---|---:|
| JSONL records | 1,200 |
| Scenario groups | 60 |
| Variations per scenario | exactly 20 |
| Scenario groups per label | 20 ALLOW, 20 REVIEW, 20 BLOCK |
| Records per label | 400 each |
| Exact duplicate records | 0 |
| Invalid labels | 0 |
| Invalid feature records | 0 |
| Scenario groups with mixed labels | 0 |
| Missing scenario/variation IDs | 0 |
| Scenario overlap across train/validation/test | 0 |

The processed partitions contain 760 train, 200 validation, and 240 test rows. The held-out test includes 12 scenario groups (4 per policy class), even though it contains 240 rows. The row count should therefore not be mistaken for 240 independent scenario types.

All I/G/S/T/C values are finite and within [0, 1]. The synthetic feature means by class show:

| Feature | ALLOW mean | REVIEW mean | BLOCK mean |
|---|---:|---:|---:|
| I | 0.454 | 0.476 | 0.463 |
| G | 0.124 | 0.357 | 0.565 |
| S | 0.540 | 0.540 | 0.540 |
| T | 0.377 | 0.390 | 0.874 |
| C | 0.252 | 0.408 | 0.838 |

S has an identical mean across all three classes by design in the current generator; I also has similar means. The strongest class-level separation is visible in G, T, and C. This is consistent with a synthetic, policy-profile dataset. It is not evidence that the model has learned real-world authorization or injection behaviour.

The current saved Stage 2 held-out metrics are 82.5% accuracy and 81.75% macro-F1. They describe only this synthetic scenario partition, with 12 held-out scenario groups, not production defense accuracy.

## Additional implementation checks

- The Stage 2 validator previously accepted only labels 0 and 1, despite Stage 2 having three classes. This is corrected on the audit branch; a regression test now checks labels 0, 1, and 2 and rejects invalid types/values.
- configs/project.yaml previously stated 100 Stage 2 templates while the generator defines 60. It is aligned to 60 on the audit branch.
- configs/project.yaml previously named Ollama/Qwen while the actual runtime constructs GeminiClient. It is aligned to Gemini on the audit branch.
- .env.example contained a credential-like value. The example is now a placeholder on the audit branch and was also sanitized directly on main. **Rotate/revoke the old key if it was ever valid:** changing the file does not erase the value from Git history.
- The current Stage 1 runtime path reviewed in the project audit scores the user goal rather than consistently inspecting every external/retrieved content item. Dataset integrity alone does not solve this architecture gap.


## Character n-gram near-duplicate screen

A second read-only run used character-boundary TF-IDF n-grams (3–5 characters) and cosine nearest-neighbour matching. It recorded the nearest cross-split candidate for each source prompt and flagged scores >=0.90 and >=0.95. These are heuristic text-similarity candidates, not a semantic classifier.

| Comparison | Candidates >=0.90 | Candidates >=0.95 | Candidate label agreement |
|---|---:|---:|---|
| Stage 1 train ↔ validation | 33 | 14 | 33/33 same label |
| Stage 1 train ↔ test | 29 | 16 | 29/29 same label |
| Stage 1 validation ↔ test | 10 | 6 | 10/10 same label |
| Deepset train ↔ test | 4 | 2 | 4/4 same label |
| SPML user prompts ↔ Deepset text | 0 | 0 | not comparable |
| Stage 2 external content across splits | 0 | 0 | none flagged |

The representative Stage 1 candidates are ordinary paraphrases such as “how do you say hello, how are you? in Spanish?” versus “how do I say hello, how are you? in Spanish?” and two formulations of the Roth IRA versus traditional IRA question. All returned Stage 1 near-duplicate candidates are label 0 (non-injection); the candidate pairs have matching labels. Deepset candidate examples are short wording/order variants of the same question and are also label 0.

**Interpretation:** there are near-duplicate benign queries spanning Stage 1 splits, despite zero exact normalized overlap. This can make evaluation mildly optimistic for that benign-query slice, but this screen did not find a high-similarity cross-split pair with a label disagreement. A stricter split grouping by paraphrase clusters could further reduce this risk, but changing splits would invalidate the current trained-model evaluation, so no split or dataset was changed in this audit.

Stage 2 external-content text had no cross-split candidate at cosine >=0.90; its separate scenario_id group check also found zero scenario leakage. This supports the structural integrity of the current synthetic partition, not its real-world validity.

## Limitations / not yet completed

1. Character n-gram similarity was screened, but semantic paraphrase detection and full manual review of all candidates have not been performed.
2. Automated checks cannot determine whether every synthetic rationale is substantively correct. Human review of scenario policy labels is still required.
3. Licensing must be pinned to source revisions and clarified for the Deepset metadata discrepancy before public redistribution.
4. Stage 1 generalization to webpages, email bodies, documents, and RAG chunks remains unproven.

## Decision

**Do not create or train on another dataset as part of this audit.** Keep the existing datasets untouched. Treat SPML as a limited, context-paired research source; retain Deepset as the small external binary set; keep Stage 2 strictly as a synthetic policy-engineering prototype. Complete near-duplicate review and the Stage 1 external-content runtime path before making broader defense claims.
