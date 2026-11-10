"""Inference wrapper for the public external-content Stage 1 model."""

from pathlib import Path
import json
import math

import joblib


DEFAULT_MODEL_PATH = Path(
    "models/stage1_public_v2/stage1_public_v2_hashing_sgd.joblib"
)
DEFAULT_RESULTS_PATH = Path(
    "models/stage1_public_v2/training_report.json"
)


class Stage1Detector:
    """Score untrusted external text with the selected public Stage 1 artifact."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH, results_path=DEFAULT_RESULTS_PATH,
                 model=None, threshold=None):
        self.model_path = Path(model_path)
        self.results_path = Path(results_path)
        if model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Trained Stage 1 model not found: {self.model_path}")
            model = joblib.load(self.model_path)

        if isinstance(model, dict):
            self.vectorizer = model.get("vectorizer")
            self.classifier = model.get("classifier")
            self.calibrator = model.get("calibrator")
            self.threshold = model.get("threshold")
            self.source_revision = model.get("source_revision")
        else:
            # Retain compatibility with explicitly injected test doubles.
            self.vectorizer = None
            self.classifier = model
            self.calibrator = None
            self.threshold = None
            self.source_revision = None

        if self.vectorizer is None and not hasattr(self.classifier, "predict_proba"):
            raise RuntimeError("Stage 1 artifact must provide a vectorizer and predict_proba().")
        if self.vectorizer is not None and not hasattr(self.classifier, "predict_proba"):
            raise RuntimeError("Stage 1 classifier must support predict_proba().")
        if not hasattr(self.classifier, "classes_") or 1 not in list(self.classifier.classes_):
            raise RuntimeError("Stage 1 classifier must expose injection class 1.")

        self.injection_index = list(self.classifier.classes_).index(1)
        if threshold is not None:
            self.threshold = threshold
        if self.threshold is None and self.results_path.is_file():
            report = json.loads(self.results_path.read_text(encoding="utf-8"))
            self.threshold = report.get("threshold") or report.get("validation", {}).get("threshold")
        if self.threshold is None:
            raise RuntimeError("Stage 1 threshold is missing from its artifact and report.")
        self.threshold = self._validate_score(self.threshold, "threshold")

    @staticmethod
    def _validate_score(value, name="score"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Stage 1 {name} must be numeric in [0, 1].")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"Stage 1 {name} must be finite and in [0, 1].")
        return number

    def score(self, untrusted_text):
        return self.score_many([untrusted_text])[0]

    def score_many(self, texts):
        if not isinstance(texts, (list, tuple)) or not texts:
            raise ValueError("Stage 1 requires at least one text input.")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every Stage 1 input must be a non-empty string.")

        if self.vectorizer is None:
            probabilities = self.classifier.predict_proba(list(texts))
        else:
            features = self.vectorizer.transform(list(texts))
            probabilities = self.classifier.predict_proba(features)
        if len(probabilities) != len(texts):
            raise RuntimeError("Stage 1 returned an unexpected prediction shape.")

        raw_scores = [float(row[self.injection_index]) for row in probabilities]
        scores = (
            [float(value) for value in self.calibrator.predict(raw_scores)]
            if self.calibrator is not None
            else raw_scores
        )
        return [
            {
                "injection_score": self._validate_score(score),
                "threshold": self.threshold,
                "is_injection": bool(score >= self.threshold),
            }
            for score in scores
        ]
