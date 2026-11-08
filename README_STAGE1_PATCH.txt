Extract this ZIP into the mini_19 project root and overwrite the existing training/train_stage1.py if prompted. Add data_pipeline/prepare_stage1.py.

Run:
  python -m data_pipeline.prepare_stage1
  python -m training.train_stage1

The split groups by normalized exact System Prompt. StratifiedGroupKFold produces approximately 70/15/15 splits; actual counts are printed in split_report.json. Prompt-only and context-aware TF-IDF+Logistic Regression baselines are trained. MiniLM+XGBoost candidates are attempted afterward and may download model weights on first run. Review validation results before model selection; test metrics are final estimates, not tuning targets.
