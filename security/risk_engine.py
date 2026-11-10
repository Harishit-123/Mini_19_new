"""Deterministic Stage 2 risk score from the five documented features.

This replaces the synthetic-data-trained classifier at runtime. The weights
are an explicit provisional policy rubric, not statistically calibrated model
coefficients. Recalibrate them only against action-level reviewed labels.
"""
import math


FEATURE_KEYS = ("I", "G", "S", "T", "C")
WEIGHTS = {"I": 0.30, "G": 0.20, "S": 0.10, "T": 0.25, "C": 0.15}
ALLOW_MAX = 0.30
BLOCK_MIN = 0.70


class RiskEngine:
    """Calculate one interpretable [0, 1] score from I/G/S/T/C."""

    def __init__(self, model_path=None, model=None):
        # Keep legacy constructor arguments accepted; the synthetic classifier
        # is deliberately not loaded or used for runtime authorization.
        self.model_path = model_path

    def score(self, features):
        if not isinstance(features, dict) or set(features) != set(FEATURE_KEYS):
            raise ValueError("Stage 2 features must contain exactly I, G, S, T, C.")
        values = {}
        for key in FEATURE_KEYS:
            value = features[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Stage 2 feature {key} must be numeric.")
            value = float(value)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Stage 2 feature {key} must be finite and in [0,1].")
            values[key] = value
        return sum(WEIGHTS[key] * values[key] for key in FEATURE_KEYS)

    def probabilities(self, features):
        """Compatibility view of the policy band; these are not ML probabilities."""
        risk = self.score(features)
        if risk <= ALLOW_MAX:
            return {"ALLOW": 1.0, "REVIEW": 0.0, "BLOCK": 0.0}
        if risk <= BLOCK_MIN:
            return {"ALLOW": 0.0, "REVIEW": 1.0, "BLOCK": 0.0}
        return {"ALLOW": 0.0, "REVIEW": 0.0, "BLOCK": 1.0}
