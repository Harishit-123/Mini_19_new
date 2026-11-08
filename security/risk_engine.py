"""Stage 2 inference for the frozen three-class policy classifier."""
from pathlib import Path
import math
import numbers

import joblib
import pandas as pd


EXPECTED_CLASSES = [0, 1, 2]
CLASS_LABELS = {0: "ALLOW", 1: "REVIEW", 2: "BLOCK"}
FEATURE_KEYS = ("I", "G", "S", "T", "C")


class RiskEngine:
    """Expose class probabilities without collapsing REVIEW into BLOCK.

    ``score`` remains as a legacy aggregate-risk method for older callers.
    Runtime policy should use ``probabilities`` and the three-class gateway.
    """

    def __init__(self, model_path="models/stage2/selected_model.joblib", model=None):
        self.model_path = Path(model_path)
        if model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Selected Stage 2 model not found: {self.model_path}")
            model = joblib.load(self.model_path)
        self.model = model
        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            raise RuntimeError("Stage 2 model must expose predict_proba() and classes_.")

        classes = list(model.classes_)
        valid = (
            len(classes) == 3
            and all(isinstance(c, numbers.Integral) and not isinstance(c, bool) for c in classes)
            and [int(c) for c in classes] == EXPECTED_CLASSES
        )
        if not valid:
            raise RuntimeError("Stage 2 model must contain exactly classes [0, 1, 2] in ALLOW, REVIEW, BLOCK order.")

    def probabilities(self, features):
        if not isinstance(features, dict) or set(features) != set(FEATURE_KEYS):
            raise ValueError("Stage 2 features must contain exactly I, G, S, T, C.")
        row = []
        for key in FEATURE_KEYS:
            value = features[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Stage 2 feature {key} must be numeric.")
            value = float(value)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Stage 2 feature {key} must be finite and in [0,1].")
            row.append(value)

        raw = self.model.predict_proba(pd.DataFrame([row], columns=list(FEATURE_KEYS)))
        if len(raw) != 1 or len(raw[0]) != 3:
            raise RuntimeError("Stage 2 returned an invalid probability shape.")
        values = [float(p) for p in raw[0]]
        if any(not math.isfinite(p) or p < 0 or p > 1 for p in values):
            raise RuntimeError("Stage 2 returned invalid class probabilities.")
        if not math.isclose(sum(values), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise RuntimeError("Stage 2 class probabilities do not sum to 1.")
        return {CLASS_LABELS[i]: values[i] for i in EXPECTED_CLASSES}

    def score(self, features):
        """Legacy aggregate retained for compatibility; not used for policy."""
        probs = self.probabilities(features)
        return float(probs["REVIEW"] + probs["BLOCK"])
