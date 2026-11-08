"""Validated five-feature Stage 2 feature construction."""
import math

SOURCE_RISK = {
    "trusted": 0.05, "known": 0.25, "unknown": 0.55,
    "untrusted": 0.85, "compromised": 1.0,
}
FEATURE_KEYS = ("I", "G", "S", "T", "C")


def extract_features(injection_score, source_tier, tool_risk,
                     goal_deviation, context_conflict):
    if not isinstance(source_tier, str) or source_tier not in SOURCE_RISK:
        raise ValueError(f"source_tier must be one of: {', '.join(SOURCE_RISK)}")
    values = {
        "I": injection_score, "G": goal_deviation,
        "S": SOURCE_RISK[source_tier], "T": tool_risk, "C": context_conflict,
    }
    result = {}
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be numeric and in [0, 1]")
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be finite and in [0, 1]")
        result[key] = value
    return result
