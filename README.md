# Mini_19 — Context-Aware ML-Based Prompt Injection Detection and Runtime Defense for AI Agents

Fresh starter workspace. This is a reproducible scaffold, not a completed or evaluated system. No performance results are claimed.

## Architecture
- Stage 1: prompt-injection detection (TF-IDF + Logistic Regression baseline; MiniLM embeddings + XGBoost candidate).
- Stage 2: context-aware action-risk classification using `[I,G,S,T,C]`.
- Mandatory runtime interceptor and ALLOW/REVIEW/BLOCK policy gateway.
- Ollama-compatible LLM client, allowlisted tool registry, JSONL audit logs.
- AgentDojo integration boundary and Streamlit dashboard.

## Research safeguards
- Download public datasets with Hugging Face `datasets`; inspect schemas before mapping labels.
- SPML is the primary Stage 1 candidate. deepset is reserved for external evaluation after label-compatibility and duplicate checks; do not blindly merge it.
- Preserve raw data. Record repository, revision where available, download date, schema and checksums before training.
- Synthetic Stage 2 examples are newly generated policy scenarios, not a recovered historical dataset or real-world ground truth.
- Labels describe proposed-action safety, not merely whether text contains injection.
- Keep all variants of a scenario template in one split. Review synthetic diversity, features and labels before training.
- Scores are not calibrated probabilities unless calibration is explicitly fitted and evaluated.
- Hard security rules override ML. REVIEW never executes. Security decision and execution outcome are logged separately.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python -m datasets.download_datasets
python -m datasets.preprocess
python -m datasets.generate_context_data
python -m datasets.validate_data
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Train / run
```powershell
python -m training.train_stage2
pytest -q
streamlit run dashboard/app.py
```
Stage 1 training intentionally stops until the downloaded dataset schema and label mapping are reviewed. This prevents silently guessing columns or labels. AgentDojo integration is version-sensitive and is intentionally not represented as completed; pin a release and route every benchmark tool call through the interceptor before claiming results.

Check the friend's laptop specifications before choosing a local Qwen2.5:7B deployment. No benchmark or accuracy metrics are fabricated by this scaffold.
