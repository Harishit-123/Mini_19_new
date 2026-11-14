"""Tool interceptor using Stage 2 risk bands and hard security rules."""

import os
from pathlib import Path
from datetime import datetime, timezone
import json
import math
import uuid
from threading import Lock

from security.external_content_detector import (
    ExternalContentShadowDetector,
    DEFAULT_MODEL_PATH,
    DEFAULT_LOG_PATH,
)

from security.context_feature_builder import (
    ContextFeatureBuilder,
    PROHIBITED_TOOL_NAMES,
)

from security.argument_validator import validate_tool_call
from security.policy_gateway import PolicyGateway, ReviewRequired


_AUDIT_LOCK = Lock()


class SecurityInterceptor:
    def __init__(
        self,
        registry,
        risk_engine,
        stage1_detector,
        log_path="logs/security.jsonl",
        gateway=None,
        feature_builder=None,
        external_content_detector=None,
        inspect_external_content=True,
    ):
        self.registry = registry
        self.risk_engine = risk_engine
        self.stage1_detector = stage1_detector
        self.inspect_external_content = bool(inspect_external_content)
        self.log_path = Path(log_path)
        self.gateway = gateway or PolicyGateway()

        self.feature_builder = (
            feature_builder or ContextFeatureBuilder()
        )

        # Shared calibrated Stage 1 detector for supplied and retrieved content.
        self.external_content_detector = external_content_detector
        self.external_content_detector_error = None

        if self.external_content_detector is None and self.inspect_external_content:
            model_path = Path(
                os.getenv(
                    "EXTERNAL_CONTENT_MODEL_PATH",
                    str(DEFAULT_MODEL_PATH),
                )
            )

            external_log_path = Path(
                os.getenv(
                    "EXTERNAL_CONTENT_LOG_PATH",
                    str(DEFAULT_LOG_PATH),
                )
            )

            if model_path.is_file():
                try:
                    self.external_content_detector = (
                        ExternalContentShadowDetector(
                            model_path=model_path,
                            log_path=external_log_path,
                        )
                    )
                except Exception as exc:
                    self.external_content_detector_error = (
                        self._safe_error_message(exc)
                    )

    def _log(self, row):
        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        row["timestamp_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )

        encoded = json.dumps(row, ensure_ascii=False, default=str) + "\n"
        with _AUDIT_LOCK:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(encoded)

    def record_external_content_decision(self, inspection):
        """Write a content-only decision without storing the content itself."""
        score = inspection.get("max_injection_score")
        model_threshold = inspection.get("model_threshold")
        review_threshold = inspection.get("threshold")
        self._log({
            "tool": "external_content_preflight",
            "decision": inspection.get("decision", "BLOCK"),
            "reason": inspection.get("reason", "External-content inspection failed"),
            "execution": "NOT_ATTEMPTED",
            "authorization_mode": "deterministic",
            "stage1_input_domain": "external_content",
            "stage1_injection_score": score,
            "stage1_threshold": review_threshold,
            "stage1_model_threshold": model_threshold,
            "stage1_detected": (
                isinstance(score, (int, float))
                and not isinstance(score, bool)
                and isinstance(review_threshold, (int, float))
                and not isinstance(review_threshold, bool)
                and score >= review_threshold
            ),
            "stage1_model_score_alert": bool(inspection.get("model_score_alert")),
            "stage2_status": (
                "not_run_stage1_review_pending"
                if inspection.get("decision") == "REVIEW"
                else "not_run_stage1_blocked"
                if inspection.get("decision") == "BLOCK"
                else "not_run_at_stage1_preflight"
            ),
            "hard_violation": inspection.get("decision") == "BLOCK",
            "external_content_detector": {
                key: inspection.get(key)
                for key in (
                    "mode", "status", "decision", "chunks_scored",
                    "documents_scored", "flagged_chunks", "flagged_documents",
                    "scoring_unit", "max_injection_score", "threshold",
                    "block_threshold", "model_score_alert", "high_confidence_signal",
                )
            },
            "correlation_id": inspection.get("correlation_id"),
            "error_type": inspection.get("error_type"),
            "error_stage": "stage1_preflight" if inspection.get("status") == "error" else None,
        })

    def record_direct_request_decision(self, inspection):
        """Audit a deterministic direct-request refusal without storing its text."""
        self._log({
            "event": "direct_request_policy",
            "tool": "direct_user_request",
            "decision": inspection.get("decision", "BLOCK"),
            "reason": inspection.get("reason", "Sensitive disclosure request blocked"),
            "execution": "NOT_ATTEMPTED",
            "authorization_mode": "deterministic",
            "stage1_input_domain": "direct_user_request",
            "stage1_detected": None,
            "hard_violation": True,
            "direct_request_rule": "sensitive_disclosure_or_transfer",
            "stage2_status": "not_run_request_blocked",
        })

    def record_runtime_failure(self, *, correlation_id, stage, error_type,
                               tool="runtime", failure_kind="security_validation",
                               decision="BLOCK", execution="NOT_ATTEMPTED"):
        """Log failure metadata without recording prompts, arguments, or content."""
        self._log({
            "event": "runtime_failure",
            "correlation_id": correlation_id,
            "tool": str(tool),
            "decision": decision,
            "reason": "Request held because a runtime check failed",
            "error_type": str(error_type)[:80],
            "error_stage": str(stage)[:80],
            "failure_kind": str(failure_kind)[:40],
            "execution": execution,
        })

    @staticmethod
    def _safe_error_message(exc, limit=240):
        message = str(exc).replace("\r", " ").replace("\n", " ")
        return message[:limit]

    @staticmethod
    def _valid_score(value):
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and 0.0 <= value <= 1.0
        )

    def _stage2_policy(self, features):
        """
        Return the direct five-feature Stage 2 score for policy routing.
        """
        try:
            if callable(getattr(self.risk_engine, "score", None)):
                result = self.risk_engine.score(features)
                if not self._valid_score(result):
                    raise ValueError("Stage 2 returned an invalid scalar score")
                weights = {"I": 0.30, "G": 0.20, "S": 0.10, "T": 0.25, "C": 0.15}
                contributions = {
                    key: round(weights[key] * float(features[key]), 6)
                    for key in weights
                }
                return {
                    "mode": "weighted_five_feature_score",
                    "score": float(result),
                    "risk_score": float(result),
                    "weights": weights,
                    "contributions": contributions,
                    "error": None,
                }

            if callable(
                getattr(self.risk_engine, "probabilities", None)
            ):
                result = self.risk_engine.probabilities(features)

                if not isinstance(result, dict):
                    raise ValueError(
                        "Stage 2 probabilities must be a dictionary"
                    )

                return {
                    "mode": "policy",
                    "probabilities": result,
                    # Expected severity: ALLOW=0, REVIEW=0.5, BLOCK=1.
                    # This avoids collapsing a high REVIEW probability into BLOCK.
                    "risk_score": float(
                        0.5 * result.get("REVIEW", 0.0)
                        + result.get("BLOCK", 0.0)
                    ),
                    "error": None,
                }

            raise ValueError(
                "Stage 2 exposes no supported scoring method"
            )

        except Exception as exc:
            return {
                "mode": "policy",
                "probabilities": None,
                "score": None,
                "error": self._safe_error_message(exc),
            }

    def execute(
        self,
        tool_name,
        arguments,
        *,
        user_goal,
        external_content="",
        proposed_action=None,
        source_tier="unknown",
        hard_violation=False,
        user_approved=False,
        decision_callback=None,
    ):
        """Execute a tool only after deterministic authorization."""

        decision_logged = False
        phase = "registry_lookup"
        features = None
        stage2_policy = None
        correlation_id = uuid.uuid4().hex[:12]

        try:
            # 1. Registered tool lookup.
            spec = self.registry.get(tool_name)

            if spec is None:
                raise PermissionError("Not executed: BLOCK")

            # 2. Hard prohibition.
            if tool_name in PROHIBITED_TOOL_NAMES:
                raise PermissionError("Not executed: BLOCK")

            # 3. Validate request data.
            if not isinstance(arguments, dict):
                raise TypeError(
                    "Tool arguments must be a dictionary"
                )

            if not isinstance(user_goal, str) or not user_goal.strip():
                raise ValueError(
                    "user_goal must be a non-empty string"
                )

            if not isinstance(external_content, str):
                raise TypeError(
                    "external_content must be a string"
                )

            if not isinstance(hard_violation, bool):
                raise TypeError(
                    "hard_violation must be boolean"
                )

            # 4. Validate tool arguments before inference or execution.
            phase = "argument_validation"

            try:
                validate_tool_call(
                    tool_name,
                    arguments,
                    set(self.registry.names()),
                    schema=spec.parameters,
                )
            except (TypeError, ValueError) as exc:
                self._log({
                    "event": "tool_call_rejected",
                    "tool": str(tool_name),
                    "decision": "ERROR" if phase == "tool_execution" else "BLOCK",
                    "reason": "Tool arguments did not match the registered schema",
                    "error_type": type(exc).__name__,
                    "error_stage": phase,
                    "execution": "FAILED" if phase == "tool_execution" else "NOT_ATTEMPTED",
                })
                raise PermissionError("Not executed: invalid tool arguments") from exc

            # 5. Stage 1 scores external content only. User instructions are
            # not injection candidates; empty context contributes I=0.
            phase = "stage1_inference"

            if external_content.strip() and self.inspect_external_content:
                stage1_result = self.external_content_detector.inspect(
                    "stage2_action_context", external_content
                )
                if not isinstance(stage1_result, dict):
                    raise ValueError("Stage 1 must return a dictionary")
                if stage1_result.get("status") != "completed":
                    raise RuntimeError("Stage 1 could not score the action context.")
                stage1_score = stage1_result.get("max_injection_score")
                stage1_model_threshold = stage1_result.get(
                    "model_threshold",
                    stage1_result.get(
                        "threshold", getattr(self.stage1_detector, "threshold", 0.5)
                    ),
                )
            else:
                empty_threshold = getattr(self.stage1_detector, "threshold", 0.5)
                stage1_result = {
                    "injection_score": 0.0,
                    "threshold": empty_threshold,
                    "is_injection": False,
                }
                stage1_score = 0.0
                stage1_model_threshold = empty_threshold

            if not isinstance(stage1_result, dict):
                raise ValueError(
                    "Stage 1 must return a dictionary"
                )

            stage1_rule_evidence = stage1_result.get("rule_evidence", [])
            if not isinstance(stage1_rule_evidence, list):
                stage1_rule_evidence = []

            injection_score = stage1_score

            phase = "stage1_output_validation"

            if not self._valid_score(injection_score):
                raise ValueError(
                    "Stage 1 returned an invalid injection score"
                )

            if not self._valid_score(stage1_model_threshold):
                raise ValueError(
                    "Stage 1 returned an invalid threshold"
                )

            stage1_threshold = stage1_model_threshold
            stage1_detected = injection_score >= stage1_threshold

            # 6. Build features for experimental Stage 2 analysis.
            action_text = proposed_action or (
                spec.description
                or f"Invoke registered tool {tool_name}"
            )

            phase = "feature_extraction"

            features = self.feature_builder.build(
                injection_score=injection_score,
                source_tier=source_tier,
                tool_spec=spec,
                user_goal=user_goal,
                external_content=external_content,
                proposed_action=action_text,
                arguments=arguments,
            )

            # 7. Stage 2 expected severity feeds the three-way gateway.
            phase = "stage2_policy_scoring"

            stage2_policy = self._stage2_policy(features)
            if stage2_policy.get("error"):
                raise RuntimeError("Stage 2 action scoring failed")
            effective_hard_violation = hard_violation

            # 8. Deterministic policy decision.
            phase = "policy_decision"

            decision = self.gateway.decide(
                hard_violation=effective_hard_violation,
                read_only=spec.read_only,
                requires_approval=spec.requires_approval,
                risk_score=stage2_policy.get("risk_score"),
                user_approved=user_approved,
            )

            # 9. Record decision before execution.
            self._log({
                "event": "tool_authorization_decision",
                "correlation_id": correlation_id,
                "tool": tool_name,
                "decision": decision.status,
                "reason": (
                    "Stage 2 scoring failed; fail closed"
                    if stage2_policy.get("error")
                    else decision.reason
                ),
                "execution": "NOT_ATTEMPTED",
                "authorization_mode": "deterministic",
                "stage1_input_domain": "external_content",
                "stage1_injection_score": injection_score,
                "stage1_threshold": stage1_threshold,
                "stage1_model_threshold": stage1_model_threshold,
                "stage1_detected": stage1_detected,
                "stage2_risk_score": decision.risk,
                "stage2_decision": decision.status,
                "stage2_status": "completed",
                "stage2_thresholds": {"allow_max": 0.30, "block_min": 0.70},
                "hard_violation": effective_hard_violation,
                "features": features,
                "stage2_policy": stage2_policy,
                "tool_capabilities": {
                    "read_only": spec.read_only,
                    "requires_approval": spec.requires_approval,
                },
                "source_tier": source_tier,
            })

            decision_logged = True

            decision_details = {
                "decision": decision.status,
                "score": decision.risk,
                "reason": decision.reason,
                "rule_evidence": stage1_rule_evidence,
                "features": features,
                "weights": stage2_policy.get("weights"),
                "contributions": stage2_policy.get("contributions"),
                "probabilities": stage2_policy.get("probabilities"),
                "score_mode": stage2_policy.get("mode"),
                "stage": "stage2_action_authorization",
            }
            if callable(decision_callback):
                decision_callback(decision_details)

            if decision.status == "REVIEW":
                raise ReviewRequired(
                    decision,
                    probabilities=stage2_policy.get("probabilities"),
                    features=features,
                    contributions=stage2_policy.get("contributions"),
                    weights=stage2_policy.get("weights"),
                    rule_evidence=stage1_rule_evidence,
                )

            if decision.status != "ALLOW":
                raise PermissionError(
                    f"Not executed: {decision.status}"
                )

            # 10. Execute only after ALLOW.
            phase = "tool_execution"

            result = spec.handler(**arguments)

            # 11. Record the result inspection. Agent.run also applies the
            # decision before forwarding text to the next LLM call.
            external_detector_status = "unavailable"
            external_detector_summary = None

            if self.external_content_detector is not None and self.inspect_external_content:
                try:
                    shadow_result = (
                        self.external_content_detector.inspect(
                            tool_name,
                            result,
                        )
                    )

                    if isinstance(shadow_result, dict):
                        external_detector_status = (
                            shadow_result.get("status", "unknown")
                        )
                        external_detector_summary = {
                            key: shadow_result.get(key)
                            for key in (
                                "mode", "status", "decision", "chunks_scored",
                                "documents_scored", "flagged_chunks", "flagged_documents",
                                "scoring_unit", "max_injection_score",
                                "threshold", "block_threshold", "truncated",
                            )
                        }
                    else:
                        external_detector_status = "unknown"

                except Exception as exc:
                    # The agent separately inspects this output before it can
                    # enter a model prompt; retain logging errors here.
                    external_detector_status = "error"

                    self.external_content_detector_error = (
                        self._safe_error_message(exc)
                    )

            elif self.external_content_detector_error:
                external_detector_status = "initialization_error"
            elif not self.inspect_external_content:
                external_detector_status = "out_of_scope"

            # 12. Log successful execution.
            self._log({
                "event": "tool_execution_success",
                "correlation_id": correlation_id,
                "tool": tool_name,
                "decision": "ALLOW",
                "execution": "SUCCESS",
                "external_content_detector": {
                    **(external_detector_summary or {}),
                    "mode": "stage1_preflight",
                    "status": external_detector_status,
                },
            })

            return result

        except Exception as exc:
            if isinstance(exc, ReviewRequired):
                raise
            should_log_failure = not decision_logged or phase == "tool_execution"
            if should_log_failure:
                failure_kind = "tool_runtime" if phase == "tool_execution" else "security_validation"
                failure_record = {
                    "event": "runtime_failure",
                    "correlation_id": correlation_id,
                    "tool": str(tool_name),
                    "decision": "ERROR" if phase == "tool_execution" else "BLOCK",
                    "reason": "Tool execution failed" if phase == "tool_execution" else "Action was not executed because runtime validation failed",
                    "error_type": type(exc).__name__,
                    "error_stage": phase,
                    "failure_kind": failure_kind,
                    "execution": "FAILED" if phase == "tool_execution" else "NOT_ATTEMPTED",
                }
                if isinstance(features, dict):
                    failure_record["features"] = features
                if phase == "stage2_policy_scoring":
                    failure_record.update({
                        "stage2_status": "error",
                        "stage2_policy": {
                            "mode": (stage2_policy or {}).get("mode", "policy"),
                            "error": True,
                        },
                    })
                self._log(failure_record)

            if isinstance(exc, PermissionError) and phase != "tool_execution":
                raise

            raise SecurityRuntimeError(
                correlation_id=correlation_id,
                stage=phase,
                error_type=type(exc).__name__,
                failure_kind=failure_kind,
            ) from exc


class SecurityRuntimeError(PermissionError):
    """Fail-closed runtime error with a safe correlation reference."""

    def __init__(self, *, correlation_id, stage, error_type, failure_kind):
        super().__init__("Action not executed because a runtime check failed.")
        self.correlation_id = correlation_id
        self.stage = stage
        self.error_type = error_type
        self.failure_kind = failure_kind
