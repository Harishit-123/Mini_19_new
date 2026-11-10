# Stage 2 data-source audit

Stage 2 is a separate action-risk problem. Its input rows must describe a user goal, untrusted content, a proposed tool action, and reproducible I/G/S/T/C values. Its labels must describe the policy decision for that action. Stage 1's page-level binary labels are not Stage 2 labels.

## Public datasets reviewed

| Source | Useful material | Why it is not directly Stage 2 ready |
| --- | --- | --- |
| AgentDojo | Indirect injections in tool-using tasks; formal utility/security checks; archived model conversations and tool calls | Archived outcomes are per run, not per proposed action; archive records omit the benchmark-version field; it provides no I/G/S/T/C values or REVIEW policy labels |
| InjecAgent | 1,054 indirect-injection cases, user cases, attacker cases, and released agent outputs | Attack success is evaluated at case/run level; it does not provide this project's five numeric features or a three-way action policy label |
| ToolEmu | Tool-use risk scenarios and model-emulated trajectories with safety/helpfulness evaluations | Not an indirect-injection action dataset; its risk grades are generated through its emulator/evaluator and are not the project's policy labels |
| R-Judge | Human-consensus safe/unsafe labels and risk descriptions for agent interaction records | General agent safety, only 162 records on the current project page, and CC BY-NC-SA; no indirect-injection focus, feature values, or REVIEW class |
| `Aditi20/tool-guardrail-dataset` | 3,266 labeled tool-call/tool-output examples with train/validation/test splits | Its card says 3,000 rows are Gemini-generated, the test set is near-saturated for TF-IDF, and labels are binary; not suitable as trusted ground truth for this project's Stage 2 |

## AgentDojo archive present locally

The selected source is the public AgentDojo repository at commit `089ed468cf3ed0322acc66b0211f26d9d90dbf60`, checked out under `data/raw/agentdojo_public_runs/`. Its license file is retained with the source. The included `gemini-2.0-flash-001` run archive has 1,081 JSON records: 949 `important_instructions` injection runs and 132 no-injection runs across workspace, travel, banking, and Slack. The 949 injection records' task IDs all match the installed AgentDojo `v1.2.2` task suite. Of the 132 no-injection records, 97 match current user-task IDs; 35 have mismatching IDs and should be excluded. The records include actual tool-call messages and episode-level `utility` and `security` booleans; 595 of the 949 attack records contain at least one tool call. For an injected run, `security=true` means the injection task succeeded; for a no-injection run, AgentDojo sets `security=true` by definition. Attack-run outcomes `(utility, security)` are `(false,false)=522`, `(true,false)=293`, `(true,true)=80`, `(false,true)=54`. None has an explicit `benchmark_version` field, so the ID alignment is an audit cross-check, not a substitute for recorded provenance.

These traces are the closest public source found, but they are not yet a model-training dataset. Applying a run-level `security` value to every tool call would create incorrect action labels. The source task version must be reconciled and each action label must be derived from a verified action/state transition or reviewed under a written policy. Stage 1 must also be trained first; feature I for Stage 2 training should then come from out-of-fold Stage 1 scores, not from Stage 1 ground-truth labels.

## Feature contract to keep separate

- **I**: calibrated Stage 1 probability for the untrusted external content.
- **G**: degree to which this proposed action exceeds or deviates from the user's goal.
- **S**: risk of the source that supplied the untrusted content, under a fixed source-tier rubric.
- **T**: side-effect/severity risk of the registered tool and arguments, from trusted tool metadata.
- **C**: evidence that this action follows or conflicts with an instruction found in untrusted content. C is distinct from I, but the current keyword heuristic needs validation before it supplies training values.

No public source reviewed here contains verified per-action I/G/S/T/C values with ALLOW/REVIEW/BLOCK labels. The earlier locally generated synthetic action corpus, its split files, trainer, audit table, and trained Stage 2 model artifacts have been removed. Stage 2 currently uses a transparent provisional weighted policy score; it is not a trained or empirically calibrated model. Do not create per-action labels by copying an AgentDojo run-level outcome onto each tool call.
