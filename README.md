# Mini_19

Mini_19 is a prototype agent runtime that screens untrusted external content and authorizes registered tool actions.

## Runtime flow

1. A user request is interpreted by the Gemini-backed agent. A small deterministic rule blocks explicit requests to reveal or transmit sensitive system configuration or credentials. Stage 1 is for external content, not a classifier for user prompts.
2. Supplied text, uploaded documents, and pasted URLs are screened by the public-data Stage 1 model before being passed to Gemini. High scores enter review; automatic blocking also requires a direct high-confidence injection cue. A Stage 1 review stops the request before Stage 2 runs.
3. Search results, fetched pages, and external tool results are screened before they can be sent back to Gemini.
4. Every proposed registered tool action is checked by deterministic capability/argument rules and a provisional five-feature Stage 2 policy score. Stage 2 runs for tool actions; it does not run for a user request that needs no tool.
5. The audit log records decisions and safe diagnostic metadata without storing document excerpts or prompts.

## Stage 1 and Stage 2

Stage 1 scores sentence-aligned chunks of about 500 characters, blends each chunk's scores from the existing and paired-injection-span models (75/25), and uses the highest blended chunk score for the document decision. The default review threshold (`0.7403`) was selected on validation to reach at least 90% recall; it achieved 92.14% recall at 23.04% FPR on the fixed-threshold test evaluation. This high-recall setting sends many benign items to human review. A lower-review alternative threshold (`0.8718`) achieves 76.67% validation recall at a 5% FPR ceiling and 78.37% test recall at 3.47% FPR. These are alert/detection metrics, not attack-prevention rates. Alerts require review and are not automatic blocks unless the separate high-confidence cue rule also matches. Full-document scoring remains the training/reporting baseline. The score is not a calibrated probability of an attack in arbitrary documents or webpages. See `evaluation/results/improvement/PAIRED_CHUNK_ENSEMBLE.md` for results and limitations. The single-model chunk result is in `evaluation/results/improvement/CHUNK_SIZE_500.md`. The public held-out length/source breakdown is in `models/stage1_public_v2/document_length_evaluation.json` and is diagnostic, not threshold tuning.

Stage 2 uses the transparent provisional score `0.30*I + 0.20*G + 0.10*S + 0.25*T + 0.15*C`, with ALLOW through 0.30, REVIEW above 0.30 through 0.70, and BLOCK above 0.70. The UI exposes feature values and weighted contributions. This is a hand-set rubric, not a learned or calibrated probability. Goal alignment compares the user task with the proposed action; quoted injection text alone should not create action risk. There is no trustworthy public dataset labeled for proposed actions and outcomes, so Stage 2 is not trained.

## Registered tools

- `get_utc_time`, `search_project_knowledge` (local, read-only)
- `calculate` (bounded arithmetic parser; no code execution)
- `calculate_statistics` (count, sum, mean, median, minimum, and maximum for up to 1,000 numbers)
- `convert_units` (local length, mass, volume, and temperature conversions)
- `search_web` and `fetch_webpage` (read-only public-web retrieval; retrieved text is screened before model use)

No email, shell, file-write, purchase, or credential-access tool is registered.

## Diagnostics

Runtime errors return a correlation reference, failing phase, and exception type. Audit records omit prompts, tool arguments, document text, and raw exception messages. Malformed JSONL entries are counted in the monitor. Retrieval, model, policy, security-validation, and tool-execution failures are reported separately.

## Run locally on Windows

Put the Gemini API key in the local `.env` file. Do not commit real credentials or put them in `.env.example`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open the URL printed by Vite. API health is available at `http://127.0.0.1:8000/api/health`.
