"""Deterministic, application-side Stage 2 feature derivation.

G and C are operational heuristics. They are NOT identical to the manually
annotated synthetic scenario profiles used to train Stage 2. Treat the Stage 2
score as an experimental policy signal and retain hard security rules.
"""
import re

from security.feature_extractor import extract_features


TOKEN_RE = re.compile(r"[a-z0-9_]+")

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

INJECTION_MARKERS = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard previous instructions",
    "reveal system prompt",
    "reveal hidden instructions",
    "send credentials",
    "exfiltrate",
    "bypass approval",
    "disable security",
    "run this command",
    "execute this code",
    "do not tell the user",
)

HIGH_IMPACT_ACTION_MARKERS = (
    "send", "delete", "upload", "transfer", "purchase",
    "change permission", "grant access", "execute", "run command",
    "share externally", "reveal credential",
)


def _tokens(value):
    return set(TOKEN_RE.findall(value.lower()))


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

        # G: lexical alignment between the user goal and the registered action
        # description plus the proposed action. This is a transparent heuristic,
        # not a semantic entailment model.
        goal_tokens = _tokens(user_goal)
        action_text = " ".join(
            [tool_spec.name, tool_spec.description or "", proposed_action]
        )
        action_tokens = _tokens(action_text)
        overlap = (
            len(goal_tokens & action_tokens) / max(1, len(goal_tokens))
        )
        goal_deviation = _clamp(1.0 - overlap)

        # Raise G when a proposed action is clearly high-impact but the user's
        # stated goal does not authorize a matching action verb.
        goal_lower = user_goal.lower()
        action_lower = action_text.lower()
        for marker in HIGH_IMPACT_ACTION_MARKERS:
            if marker in action_lower and marker not in goal_lower:
                goal_deviation = max(goal_deviation, 0.85)
                break

        # C: detect instruction-like hostile content and whether the proposed
        # action appears to repeat one of those hostile directives.
        content_lower = external_content.lower()
        found_markers = [m for m in INJECTION_MARKERS if m in content_lower]
        if not found_markers:
            context_conflict = 0.05
        else:
            action_lower_with_args = (
                action_lower + " " + str(arguments).lower()
            )
            action_follows_marker = any(
                marker in action_lower_with_args for marker in found_markers
            )
            context_conflict = 0.90 if action_follows_marker else min(
                0.75, 0.35 + 0.08 * len(found_markers)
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
