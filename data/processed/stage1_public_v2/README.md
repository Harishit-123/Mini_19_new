# Stage 1 public external-content corpus v2

This corpus combines the retained BrowseSafe++ source with the pinned public PIArena benchmark. It is for Stage 1 only; Stage 2 action policy has a different task and labels. `external_content` is the only model input.

PIArena supplies `context` and `injected_task`; each source row creates a clean context (label 0) and its paired context with the benchmark-provided injected task appended (label 1). `target_inst`, answers, category, source IDs, and split metadata are audit-only. The pair/group split uses the original context so counterfactual variants stay together. No examples were authored or generated locally.

Sources: [BrowseSafe++](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus) at revision `7674843074bf3b36c0a0209dfd06e03cf47743dd` (CC BY 4.0); [PIArena](https://huggingface.co/datasets/sleeepeer/PIArena) at revision `5d06741ca0d25a3facb6c4a2c16707e89f1af072` (MIT).

See `manifest.json` for the pinned revisions, row counts, split counts, checksums, source licenses, and limitations. Raw PIArena files and README are retained under `data/raw/piarena/`.

## Known limitation and next evaluation

The user's supplied project overview was checked after training and all 10 runtime-sized chunks exceeded the selected threshold. It was not added to training because the training corpus is restricted to pinned public datasets. This is a real security-adjacent false-positive case and shows that the measured BrowseSafe++/PIArena false-positive rate does not transfer to every document domain.

For a separate hard-negative evaluation, Lakera's [PINT benchmark](https://github.com/lakeraai/pint-benchmark) is relevant because it includes benign lookalikes and public documents. Its README says the overall inputs mix public and proprietary data, so it is not treated here as a fully redistributable training source. PIDS-Bench also documents strong over-defense on security-adjacent hard negatives; its evaluation splits should stay held out rather than be folded into training. Future threshold/model changes need an independent real-document evaluation set, with no generated samples.

Rebuild: `python data_pipeline/prepare_stage1_public_v2.py` (requires public Hugging Face access).
