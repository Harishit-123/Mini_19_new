Mini_19 AgentDojo unknown-tool audit patch

Files:
- evaluation/agentdojo_runner.py
- tests/test_agentdojo_executor_audit.py

Changes:
1. Adds AuditedToolsExecutor, a narrow wrapper around AgentDojo's ToolsExecutor.
2. Audits unknown tool proposals before delegating to AgentDojo's original
   executor, using Mini_19's existing audit hook when available.
3. Preserves AgentDojo's invalid-tool response; unknown tools are never run.
4. Adds explicit read-only task completion rules to the runner prompt.
5. Adds regression tests for audit-before-rejection and unchanged rejection.

No model, dataset, threshold, feature definition, or security runtime file changes.

Apply:
- Replace evaluation/agentdojo_runner.py with the patched file.
- Copy tests/test_agentdojo_executor_audit.py into your tests/ folder.
- Run:
  python -m pytest tests/ -v --basetemp=.pytest-temp-unknown-tool-audit

If tests pass, rerun AgentDojo with a NEW log directory.
