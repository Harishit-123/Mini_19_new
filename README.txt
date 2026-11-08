Mini_19 AgentDojo diagnostic patch

Contents:
  security/interceptor.py

Apply:
  1. Back up your current security/interceptor.py.
  2. Replace it with the file at security/interceptor.py from this ZIP.
  3. Do not change argument_validator.py, agentdojo_schema.py, either trained model,
     any dataset, thresholds, or benchmark results.
  4. Run the existing focused test suite first:
       .\.venv\Scripts\python.exe -m pytest tests/ -v --basetemp=.pytest-temp

What this patch changes:
  - Fixes JSONL output to write a real newline after each JSON record.
  - Adds error_stage and a sanitized, 240-character error_message for failures
    before a policy decision is logged.
  - Does not log tool arguments, external content, or tracebacks.
  - Preserves fail-closed behavior and the mandatory Stage 1 override.

After tests pass, run the same one-pair secured AgentDojo smoke evaluation once.
Inspect the newly written runs/mini19_agentdojo/security.jsonl entry and share it.
Do not interpret a validation BLOCK as evidence of injection detection.
