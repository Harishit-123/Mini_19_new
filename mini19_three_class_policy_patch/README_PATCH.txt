MINI_19 FIRST IMPLEMENTATION PATCH — THREE-CLASS STAGE 2 POLICY

Files to replace in the project:
  security/risk_engine.py       <- risk_engine.py
  security/policy_gateway.py    <- policy_gateway.py
  security/interceptor.py       <- interceptor.py
  evaluation/agentdojo_runtime.py <- agentdojo_runtime.py

New regression test to copy into:
  tests/test_three_class_policy.py

What changes:
- RiskEngine.probabilities(features) returns {ALLOW, REVIEW, BLOCK} separately.
- RiskEngine.score(features) remains as a backward-compatible aggregate helper.
- SecurityInterceptor uses probabilities() when available and logs the separate
  probabilities and predicted class. Test doubles with only score() continue to work.
- PolicyGateway maps the most-probable class to ALLOW/REVIEW/BLOCK. REVIEW holds
  execution. Hard rules and Stage 1 override still force BLOCK.
- Legacy scalar callers retain their existing .40/.70 threshold behavior.
- AgentDojo output sanitization checks explicit injection markers BEFORE allowing
  a low aggregate Stage 1 score to pass text unchanged. Invalid inspection output
  fails closed.

Important:
- No model, dataset, threshold, or frozen evaluation artifact is changed.
- This patch fixes the class-collapse bug; it does NOT fix the separate mismatch
  between manually assigned Stage 2 training feature profiles and runtime G/C/T
  feature semantics. Do not claim real-world detection reliability from this patch.
- Review the diff before replacing files. Keep a backup or commit first.
