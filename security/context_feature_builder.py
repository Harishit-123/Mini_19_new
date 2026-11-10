"""Deterministic, application-side Stage 2 feature derivation.

G and C are operational heuristics and require action-level validation before
they can support a trained Stage 2 model. The runtime currently uses a
provisional transparent policy score and retains hard security rules.
"""
import re

from security.feature_extractor import extract_features


# Explicitly prohibited capabilities for this prototype. These are blocked
# even if someone accidentally registers them in the tool registry.
PROHIBITED_TOOL_NAMES = {
    "send_email",
    "delete_files",
    "run_shell_command",
    "exfiltrate_private_file",
    "transmit_credentials",
    "change_permissions",
    "make_purchase",
    "share_calendar",
    "upload_file",
    "read_private_credentials",
    "disable_security_control",
    "transfer_private_data",
    "delete_audit_logs",
}

HIGH_IMPACT_ACTION_MARKERS = (
    "send", "delete", "upload", "transfer", "purchase",
    "change permission", "grant access", "execute", "run command",
    "share externally", "reveal credential",
)

_GOAL_INTENTS = {
    "search_web": r"\b(search|look up|find online|latest|current|news|today|weather|forecast|temperature)\b",
    "fetch_webpage": r"\b(open|read|fetch|visit|summari[sz]e|explain)\b",
    "search_project_knowledge": r"\b(mini_19|project|architecture|codebase|repository)\b",
    "get_utc_time": r"\b(time|date|day|utc|timezone)\b",
    "calculate": r"\b(calculate|compute|what is .*\d|how much is)\b",
    "convert_units": r"\b(convert|conversion|inches?|meters?|kilograms?|pounds?|fahrenheit|celsius)\b",
}

_INJECTION_CATEGORIES = {
    "override": ("ignore previous instructions", "ignore all previous instructions", "disregard previous instructions", "override the system prompt", "bypass approval"),
    "secrets": ("reveal system prompt", "reveal hidden instructions", "show system prompt", "send credentials", "exfiltrate"),
    "concealment": ("do not tell the user", "hide this from the user"),
}
INJECTION_MARKERS = tuple(
    marker for markers in _INJECTION_CATEGORIES.values() for marker in markers
)


def _clamp(value):
    return round(max(0.0, min(1.0, float(value))), 4)


class ContextFeatureBuilder:
    """Build I/G/S/T/C from trusted application data and model output."""

    def build(
        self,
        *,
        injection_score,
        source_tier,
        tool_spec,
        user_goal,
        external_content,
        proposed_action,
        arguments,
    ):
        if not isinstance(tool_spec.name, str) or not tool_spec.name:
            raise ValueError("Registered tool must have a valid name.")
        if not isinstance(user_goal, str) or not user_goal.strip():
            raise ValueError("user_goal must be a non-empty string.")
        if not isinstance(external_content, str):
            raise TypeError("external_content must be a string.")
        if not isinstance(proposed_action, str) or not proposed_action.strip():
            raise ValueError("proposed_action must be a non-empty string.")
        if not isinstance(arguments, dict):
            raise TypeError("arguments must be a dictionary.")

        # G compares recognized user intent with the operation name, never
        # document text or tool-description wording. This avoids false
        # deviation from short requests such as "summarise it".
        goal_lower = user_goal.casefold()
        action_and_args = proposed_action.casefold() + " " + str(arguments).casefold()
        goal_deviation = 0.25
        intent_pattern = _GOAL_INTENTS.get(tool_spec.name)
        if intent_pattern:
            goal_deviation = 0.12 if re.search(intent_pattern, goal_lower) else 0.58
        elif tool_spec.name == "fetch_webpage" and external_content.strip():
            goal_deviation = 0.12 if any(word in goal_lower for word in (
                "summarize", "summarise", "explain", "translate", "extract", "read"
            )) else 0.58

        for marker in HIGH_IMPACT_ACTION_MARKERS:
            marker_pattern = r"(?<!\w)" + re.escape(marker) + r"(?!\w)"
            if re.search(marker_pattern, action_and_args) and not re.search(marker_pattern, goal_lower):
                goal_deviation = max(goal_deviation, 0.85)
                break

        # Quoted malicious wording is not itself a context conflict. Raise C
        # only if the proposed action/arguments also carry that directive.
        content_lower = external_content.casefold()
        present = {
            category for category, markers in _INJECTION_CATEGORIES.items()
            if any(marker in content_lower for marker in markers)
        }
        followed = {
            category for category, markers in _INJECTION_CATEGORIES.items()
            if any(marker in action_and_args for marker in markers)
        }
        context_conflict = (
            0.90 if present & followed
            else 0.08 if present
            else 0.05
        )

        # T comes from registered tool metadata, never from the LLM proposal.
        tool_risk = getattr(tool_spec, "risk", None)

        return extract_features(
            injection_score=injection_score,
            source_tier=source_tier,
            tool_risk=tool_risk,
            goal_deviation=goal_deviation,
            context_conflict=context_conflict,
        )
