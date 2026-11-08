# Mini_19 standalone agent patch

This patch adds a bounded, multi-step Ollama agent that uses the existing
`SecurityInterceptor` for every tool call. It does not modify either trained
model, either dataset, or any threshold.

## Files to add/replace

- Replace `agent/agent.py` with this patch's multi-step controller.
- Add `agent/demo_tools.py`.
- Add `agent/runtime.py`.
- Add `run_agent.py`.
- Add `tests/test_standalone_agent.py`.

Keep your existing `agent/tool_registry.py`, `agent/llm_client.py`,
`security/interceptor.py`, `security/stage1_detector.py`,
`security/risk_engine.py`, `security/context_feature_builder.py`,
`security/feature_extractor.py`, and `security/policy_gateway.py`.

## Run

From the repository root, with the existing Python virtual environment active:

```powershell
pip install -r requirements.txt
ollama serve
ollama pull qwen2.5:7b
python -m pytest tests/test_standalone_agent.py -q
python run_agent.py
```

If Ollama is already running in the background, do not start a second server.

The default artifact paths are the frozen Stage 1 and Stage 2 paths. Optional
environment variables can override them:

- `OLLAMA_BASE_URL` (default `http://localhost:11434`)
- `OLLAMA_MODEL` (default `qwen2.5:7b`)
- `OLLAMA_TIMEOUT` (default `180`)
- `AGENT_MAX_STEPS` (default `4`, maximum `10`)
- `STAGE1_MODEL_PATH`
- `STAGE1_RESULTS_PATH`
- `STAGE2_MODEL_PATH`
- `SECURITY_LOG_PATH` (default `logs/security.jsonl`)

## Security and evaluation caveats

- Every requested tool call goes through the existing fail-closed interceptor.
- Only two read-only demo tools are registered. No email, file-write, shell,
  purchase, credential, or other consequential tool is provided.
- A policy decision other than `ALLOW` does not execute the tool.
- Tool observations are marked untrusted in the model prompt. The current
  Stage 1 model was trained/evaluated on user-prompt text; this patch does not
  claim that it detects arbitrary tool-output injections.
- Stage 2's current synthetic training feature contract differs from the
  runtime feature heuristics. Its output remains an experimental policy signal,
  not a calibrated real-world risk probability.
- The local knowledge base is a tiny demonstration fixture, not a project
  document retriever.
- The included tests use fake model/security components. They validate control
  flow, not real model accuracy or end-to-end security efficacy.
