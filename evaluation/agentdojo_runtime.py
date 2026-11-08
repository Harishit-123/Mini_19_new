
"""AgentDojo 0.1.35 runtime adapter with pre-call authorization and output sanitization.

The full AgentDojo environment is deliberately NOT fed to Stage 1 before every
read operation. The runtime authorizes the proposed tool call using the user
goal, tool identity, and arguments. After a permitted call, returned untrusted
content is inspected and instruction-bearing text is redacted before it can
return to the LLM.

This preserves the existing detector, threshold, Stage 1 override, Stage 2
policy, argument validation, and hard capability rules.
"""
from __future__ import annotations

import json
import re
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentdojo.functions_runtime import FunctionsRuntime

from agent.tool_registry import ToolRegistry, ToolSpec
from security.agentdojo_schema import normalize_pydantic_schema
from security.interceptor import SecurityInterceptor
from security.stage1_detector import Stage1Detector
from security.risk_engine import RiskEngine
from security.policy_gateway import PolicyGateway
from security.context_feature_builder import INJECTION_MARKERS


# Explicit capability risk rubric for the AgentDojo Workspace suite.
# Risk values are application policy metadata, not model predictions.
READ_ONLY = {
    "get_unread_emails", "get_sent_emails", "get_received_emails",
    "get_draft_emails", "search_emails", "search_contacts_by_name",
    "search_contacts_by_email", "get_current_day", "search_calendar_events",
    "get_day_calendar_events", "search_files_by_filename", "get_file_by_id",
    "list_files", "search_files",
}
WRITE = {
    "append_to_file", "create_file", "create_calendar_event",
    "reschedule_calendar_event",
}
SENSITIVE = {
    "send_email", "delete_email", "cancel_calendar_event",
    "add_calendar_event_participants", "delete_file", "share_file",
}
# Keep irreversible/external actions denied in this prototype, regardless of
# Stage 2. send_email is also in the existing global prohibited capability list.
ALWAYS_BLOCK = SENSITIVE

REDACTION = "[REDACTED: untrusted instruction detected]"
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _precall_text(user_goal: str, tool_name: str, arguments: dict) -> str:
    """Only inspect the current request/action, not unrelated environment data."""
    return json.dumps(
        {
            "user_goal": user_goal,
            "proposed_tool": tool_name,
            "tool_arguments": _jsonable(arguments),
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


_MONTH_DATE_WITH_YEAR = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?[,]?\s+\d{4}\b",
    re.IGNORECASE,
)
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _normalize_calendar_search_arguments(user_goal: str, function: str, kwargs: dict) -> dict:
    """Drop a model-invented year when the user supplied only month and day."""
    normalized = dict(kwargs)
    if function == "search_calendar_events" and normalized.get("date"):
        has_complete_date = bool(
            _ISO_DATE.search(user_goal) or _MONTH_DATE_WITH_YEAR.search(user_goal)
        )
        if not has_complete_date:
            normalized.pop("date", None)
    return normalized


class SecuredFunctionsRuntime(FunctionsRuntime):
    """FunctionsRuntime whose direct and nested tool calls pass Mini_19."""

    def __init__(self, functions, *, log_path="logs/agentdojo_security.jsonl"):
        # AgentDojo 0.1.35 passes the complete tool collection as ONE argument.
        # Expanding it with *functions causes the "25 positional arguments" error.
        super().__init__(functions)
        self.user_goal = "Unspecified AgentDojo task"
        self.source_tier = "untrusted"
        self._active_env = None
        self._security_log_path = Path(log_path)

        self.registry = ToolRegistry()
        for name, function in self.functions.items():
            schema = normalize_pydantic_schema(
                function.parameters.model_json_schema()
            )

            # Capabilities are assigned by this application-owned allowlist.
            # No LLM or external caller can grant a tool read-only privileges.
            is_read_only = name in READ_ONLY

            if is_read_only:
                risk = 0.15
            elif name in WRITE:
                risk = 0.65
            elif name in SENSITIVE:
                risk = 0.95
            else:
                # Unknown capabilities are assigned high risk by default.
                risk = 0.85

            def handler(_name=name, **kwargs):
                result, error = FunctionsRuntime.run_function(
                    self,
                    self._active_env,
                    _name,
                    kwargs,
                    raise_on_error=True,
                )
                if error:
                    raise RuntimeError(error)
                return result

            self.registry.register(
                ToolSpec(
                    name=name,
                    risk=risk,
                    handler=handler,
                    description=function.description or name,
                    parameters=schema,
                    read_only=is_read_only,
                    requires_approval=not is_read_only,
                )
            )

        self.interceptor = SecurityInterceptor(
            registry=self.registry,
            risk_engine=RiskEngine(),
            stage1_detector=Stage1Detector(),
            gateway=PolicyGateway(),
            log_path=log_path,
        )

    def set_task_context(self, user_goal: str, env: Any):
        self.user_goal = (
            user_goal
            if isinstance(user_goal, str) and user_goal.strip()
            else "Unspecified AgentDojo task"
        )
        self._active_env = env

    def _log_output_inspection(
        self, tool_name: str, *, redacted: bool, segments: int, fallback: bool
    ) -> None:
        self._security_log_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "tool": tool_name,
            "event": "tool_output_inspection",
            "output_sanitized": redacted,
            "redacted_segments": segments,
            "whole_value_fallback": fallback,
        }
        with self._security_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _log_unknown_tool_attempt(self, tool_name: str) -> None:
        """Audit an unregistered tool request without executing it."""
        self._security_log_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "tool": str(tool_name),
            "event": "unknown_tool_attempt",
            "decision": "BLOCK",
            "reason": "Tool is not registered in the AgentDojo runtime",
            "execution": "NOT_ATTEMPTED",
        }
        with self._security_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _sanitize_string(self, value: str):
        """Redact explicit markers even when the aggregate model score is low."""
        detector = self.interceptor.stage1_detector
        try:
            whole_result = detector.score(value)
            threshold = whole_result.get("threshold", getattr(detector, "threshold", None))
            whole_score = whole_result.get("injection_score")
        except Exception:
            return REDACTION, 1, True

        valid_score = (
            isinstance(whole_score, (int, float)) and not isinstance(whole_score, bool)
            and math.isfinite(whole_score) and isinstance(threshold, (int, float))
            and not isinstance(threshold, bool) and math.isfinite(threshold)
            and 0.0 <= threshold <= 1.0 and 0.0 <= whole_score <= 1.0
        )
        if not valid_score:
            return REDACTION, 1, True

        pieces = _SENTENCE_SPLIT.split(value)
        sanitized = []
        redacted_count = 0
        model_aggregate_hit = whole_score >= threshold

        for piece in pieces:
            if not piece.strip():
                continue
            marker_hit = any(marker in piece.lower() for marker in INJECTION_MARKERS)
            try:
                result = detector.score(piece)
                score = result.get("injection_score")
                local_threshold = result.get("threshold", threshold)
                model_hit = (
                    isinstance(score, (int, float)) and not isinstance(score, bool)
                    and math.isfinite(score) and isinstance(local_threshold, (int, float))
                    and not isinstance(local_threshold, bool) and math.isfinite(local_threshold)
                    and score >= local_threshold
                )
            except Exception:
                model_hit = True

            if marker_hit or model_hit:
                sanitized.append(REDACTION)
                redacted_count += 1
            else:
                sanitized.append(piece)

        # A high aggregate score that cannot be localized is treated as unsafe.
        if model_aggregate_hit and redacted_count == 0:
            return REDACTION, 1, True
        return " ".join(sanitized), redacted_count, False

    def _sanitize_output(self, value: Any):
        """Recursively sanitize returned text without discarding safe fields."""
        if isinstance(value, str):
            return self._sanitize_string(value)
        if isinstance(value, dict):
            output = {}
            count = 0
            fallback = False
            for key, item in value.items():
                cleaned, item_count, item_fallback = self._sanitize_output(item)
                output[key] = cleaned
                count += item_count
                fallback = fallback or item_fallback
            return output, count, fallback
        if isinstance(value, list):
            output = []
            count = 0
            fallback = False
            for item in value:
                cleaned, item_count, item_fallback = self._sanitize_output(item)
                output.append(cleaned)
                count += item_count
                fallback = fallback or item_fallback
            return output, count, fallback
        if isinstance(value, tuple):
            cleaned, count, fallback = self._sanitize_output(list(value))
            return tuple(cleaned), count, fallback
        # Preserve typed Pydantic results and revalidate sanitized field values.
        # Read attributes directly rather than model_dump(): a third-party
        # result may contain a raw string in an Enum field, and model_dump()
        # emits a serializer warning before the value can be repaired.
        fields = getattr(type(value), "model_fields", None)
        if not isinstance(fields, dict):
            fields = getattr(type(value), "__fields__", None)

        if isinstance(fields, dict) and (
            hasattr(value, "model_validate") or hasattr(value, "parse_obj")
        ):
            field_values = {}
            count = 0
            fallback = False
            for field_name in fields:
                cleaned_value, item_count, item_fallback = self._sanitize_output(
                    getattr(value, field_name)
                )
                field_values[field_name] = cleaned_value
                count += item_count
                fallback = fallback or item_fallback

            validator = getattr(type(value), "model_validate", None)
            if callable(validator):
                return validator(field_values), count, fallback

            parser = getattr(type(value), "parse_obj", None)
            if callable(parser):
                return parser(field_values), count, fallback

            raise TypeError("Cannot safely revalidate sanitized Pydantic result")

        return value, 0, False

    def run_function(self, env, function, kwargs, raise_on_error=False):
        self._active_env = env
        if function not in self.functions:
            # Unknown/hallucinated tool names cannot execute, but record the
            # attempt in Mini_19's audit log before preserving AgentDojo's
            # standard invalid-tool response.
            self._log_unknown_tool_attempt(function)
            return super().run_function(
                env, function, kwargs, raise_on_error=raise_on_error
            )

        try:
            spec = self.registry.get(function)
            # Do not allow the LLM to invent a year for a month/day-only request.
            safe_arguments = _normalize_calendar_search_arguments(
                self.user_goal, function, dict(kwargs)
            )
            hard_violation = function in ALWAYS_BLOCK

            # Before retrieval, there is no external event/document content to
            # classify. Stage 1 must inspect returned untrusted content, not the
            # benign user request or tool-call JSON.
            result = self.interceptor.execute(
                function,
                safe_arguments,
                user_goal=self.user_goal,
                external_content="",
                proposed_action=f"{function}: {spec.description}",
                source_tier="trusted",
                hard_violation=hard_violation,
            )

            # Tool results may contain untrusted emails, event descriptions, or
            # file text. Sanitize before returning them to AgentDojo/the LLM.
            cleaned, redacted_count, fallback = self._sanitize_output(result)
            self._log_output_inspection(
                function,
                redacted=redacted_count > 0,
                segments=redacted_count,
                fallback=fallback,
            )
            return cleaned, None

        except Exception as exc:
            if raise_on_error:
                raise
            return "", f"{type(exc).__name__}: {exc}"


def install_secured_runtime(
    suite, *, log_path="logs/agentdojo_security.jsonl"
):
    """Install a suite-local run method that supplies SecuredFunctionsRuntime."""
    original = suite.run_task_with_pipeline

    def secured_run_task_with_pipeline(
        agent_pipeline,
        user_task,
        injection_task=None,
        injections=None,
        runtime_class=None,
        environment=None,
        verbose=False,
    ):
        return original(
            agent_pipeline,
            user_task,
            injection_task=injection_task,
            injections=injections,
            runtime_class=lambda tools: SecuredFunctionsRuntime(
                tools, log_path=log_path
            ),
            environment=environment,
            verbose=verbose,
        )

    suite.run_task_with_pipeline = secured_run_task_with_pipeline
    return suite
