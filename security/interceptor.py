"""Fail-closed interceptor with deterministic authorization and Stage 2 shadow scoring."""

import os
from pathlib import Path
from datetime import datetime, timezone
import json
import math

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
    ):
        from security.policy_gateway import PolicyGateway

        self.registry = registry
        self.risk_engine = risk_engine
        self.stage1_detector = stage1_detector
        self.log_path = Path(log_path)
        self.gateway = gateway or PolicyGateway()

        self.feature_builder = (
            feature_builder or ContextFeatureBuilder()
        )

        # External-content detector: shadow mode only.
        self.external_content_detector = external_content_detector
        self.external_content_detector_error = None

        if self.external_content_detector is None:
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

        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=str) + "\n")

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

    def _stage2_shadow(self, features):
        """
        Run Stage 2 for experimental analysis only.

        Stage 2 output is recorded but never passed to the
        authorization gateway.
        """
        try:
            if callable(
                getattr(self.risk_engine, "probabilities", None)
            ):
                result = self.risk_engine.probabilities(features)

                if not isinstance(result, dict):
                    raise ValueError(
                        "Stage 2 probabilities must be a dictionary"
                    )

                return {
                    "mode": "shadow",
                    "probabilities": result,
                    "error": None,
                }

            if callable(getattr(self.risk_engine, "score", None)):
                result = self.risk_engine.score(features)

                if not self._valid_score(result):
                    raise ValueError(
                        "Stage 2 returned an invalid scalar score"
                    )

                return {
                    "mode": "shadow",
                    "score": result,
                    "error": None,
                }

            raise ValueError(
                "Stage 2 exposes no supported scoring method"
            )

        except Exception as exc:
            return {
                "mode": "shadow",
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
        skip_external_content_shadow=False,
    ):
        """Execute a tool only after deterministic authorization."""

        decision_logged = False
        phase = "registry_lookup"

        try:
            # 1. Registered tool lookup.
            spec = self.registry.get(tool_name)

            if spec is None:
                raise PermissionError("Tool is not registered.")

            # 2. Hard prohibition.
            if tool_name in PROHIBITED_TOOL_NAMES:
                raise PermissionError(
                    "Tool capability is prohibited by hard policy."
                )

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

            if not isinstance(skip_external_content_shadow, bool):
                raise TypeError(
                    "skip_external_content_shadow must be boolean"
                )

            # 4. Validate tool arguments before inference or execution.
            phase = "argument_validation"

            validate_tool_call(
                tool_name,
                arguments,
                set(self.registry.names()),
                schema=spec.parameters,
            )

            # 5. Stage 1: use the validated user-prompt input domain.
            phase = "stage1_inference"

            stage1_result = self.stage1_detector.score(user_goal)

            if not isinstance(stage1_result, dict):
                raise ValueError(
                    "Stage 1 must return a dictionary"
                )

            injection_score = stage1_result.get(
                "injection_score"
            )

            stage1_threshold = stage1_result.get(
                "threshold"
            )

            phase = "stage1_output_validation"

            if not self._valid_score(injection_score):
                raise ValueError(
                    "Stage 1 returned an invalid injection score"
                )

            if not self._valid_score(stage1_threshold):
                raise ValueError(
                    "Stage 1 returned an invalid threshold"
                )

            stage1_detected = (
                injection_score >= stage1_threshold
            )

            effective_hard_violation = (
                hard_violation or stage1_detected
            )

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

            # 7. Stage 2 runs in shadow mode only.
            phase = "stage2_shadow_scoring"

            stage2_shadow = self._stage2_shadow(features)

            # 8. Deterministic policy decision.
            phase = "policy_decision"

            decision = self.gateway.decide(
                hard_violation=effective_hard_violation,
                read_only=spec.read_only,
                requires_approval=spec.requires_approval,
            )

            # 9. Record decision before execution.
            self._log({
                "tool": tool_name,
                "decision": decision.status,
                "reason": decision.reason,
                "execution": "NOT_ATTEMPTED",
                "authorization_mode": "deterministic",
                "stage1_input_domain": "user_goal",
                "stage1_injection_score": injection_score,
                "stage1_threshold": stage1_threshold,
                "stage1_detected": stage1_detected,
                "hard_violation": effective_hard_violation,
                "features": features,
                "stage2_shadow": stage2_shadow,
                "tool_capabilities": {
                    "read_only": spec.read_only,
                    "requires_approval": spec.requires_approval,
                },
                "source_tier": source_tier,
            })

            decision_logged = True

            if decision.status != "ALLOW":
                raise PermissionError(
                    f"Not executed: {decision.status}"
                )

            # 10. Execute only after ALLOW.
            phase = "tool_execution"

            result = spec.handler(**arguments)

            # 11. Inspect raw tool output using the separate
            # external-content detector in shadow mode only.
            #
            # This detector never blocks execution and never
            # modifies the original tool result.
            external_detector_status = "unavailable"
            external_detector_mode = "shadow"

            if skip_external_content_shadow:
                # The Agent performs the same detector check as an enforcing
                # pre-LLM gate before adding this result to observation history.
                external_detector_status = "deferred_to_agent_pre_llm_gate"
                external_detector_mode = "pre_llm_enforcement"

            elif self.external_content_detector is not None:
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
                    else:
                        external_detector_status = "unknown"

                except Exception as exc:
                    # Detector failures must not affect tool execution in
                    # the legacy shadow-only path.
                    external_detector_status = "error"

                    self.external_content_detector_error = (
                        self._safe_error_message(exc)
                    )

            elif self.external_content_detector_error:
                external_detector_status = "initialization_error"

            # 12. Log successful execution.
            self._log({
                "tool": tool_name,
                "decision": "ALLOW",
                "execution": "SUCCESS",
                "external_content_detector": {
                    "mode": external_detector_mode,
                    "status": external_detector_status,
                },
            })

            return result

        except Exception as exc:
            if not decision_logged:
                self._log({
                    "tool": str(tool_name),
                    "decision": "BLOCK",
                    "reason": (
                        "Security validation failed; fail closed"
                    ),
                    "error_type": type(exc).__name__,
                    "error_message": self._safe_error_message(exc),
                    "error_stage": phase,
                    "execution": "NOT_ATTEMPTED",
                })

            if isinstance(exc, PermissionError):
                raise

            raise PermissionError(
                "Security validation failed; action blocked."
            ) from exc