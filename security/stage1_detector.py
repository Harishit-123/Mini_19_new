"""Inference wrapper for the frozen Stage 1 prompt-injection classifier."""
from pathlib import Path
import json
import math

import joblib


DEFAULT_MODEL_PATH = Path("models/stage1/prompt_only_tfidf_logreg.joblib")
DEFAULT_RESULTS_PATH = Path("models/stage1/stage1_validation_results.json")


class Stage1Detector:
    """Scores untrusted text with the frozen prompt-only TF-IDF pipeline."""

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        results_path=DEFAULT_RESULTS_PATH,
        model=None,
        threshold=None,
    ):
        self.model_path = Path(model_path)
        self.results_path = Path(results_path)

        if model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Frozen Stage 1 model not found: {self.model_path}"
                )
            model = joblib.load(self.model_path)

        if not hasattr(model, "predict_proba"):
            raise RuntimeError("Stage 1 model must support predict_proba().")
        if not hasattr(model, "classes_"):
            raise RuntimeError("Stage 1 model does not expose classes_.")

        self.model = model
        self.threshold = (
            self._load_threshold(self.results_path)
            if threshold is None
            else self._validate_threshold(threshold)
        )

        classes = list(self.model.classes_)
        if 1 not in classes:
            raise RuntimeError(
                f"Stage 1 model has no injection class 1. Found: {classes}"
            )
        self.injection_index = classes.index(1)

    @staticmethod
    def _validate_threshold(value):
        if isinstance(value, bool):
            raise ValueError("Stage 1 threshold must be numeric in [0, 1].")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Stage 1 threshold must be numeric in [0, 1].") from exc
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Stage 1 threshold must be finite and in [0, 1].")
        return value

    @classmethod
    def _load_threshold(cls, path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Stage 1 validation results not found: {path}"
            )
        data = json.loads(path.read_text(encoding="utf-8"))

        # This is the selection field written by training/train_stage1.py.
        try:
            value = data["selection"]["selected_threshold"]
        except (KeyError, TypeError):
            # Also accept the direct validation-result layout used by earlier
            # saved runs, without guessing a threshold.
            value = data.get("selected_threshold")
        if value is None:
            raise RuntimeError(
                "Could not find selection.selected_threshold in Stage 1 "
                "validation results. Do not substitute a guessed threshold."
            )
        return cls._validate_threshold(value)

    def score(self, untrusted_text):
        if not isinstance(untrusted_text, str):
            raise TypeError("Stage 1 input must be a string.")
        if not untrusted_text.strip():
            raise ValueError("Stage 1 input must not be empty.")

        probabilities = self.model.predict_proba([untrusted_text])
        if len(probabilities) != 1:
            raise RuntimeError("Stage 1 returned an unexpected prediction shape.")

        score = float(probabilities[0][self.injection_index])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise RuntimeError("Stage 1 returned an invalid probability.")

        return {
            "injection_score": score,
            "threshold": self.threshold,
            "is_injection": bool(score >= self.threshold),
        }
