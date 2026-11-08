
"""Run the final Stage 1 test evaluation exactly once."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)


DATA = Path("data/processed/stage1")
OUT = Path("models/stage1")

RESULTS_FILE = OUT / "stage1_validation_results.json"
OUTPUT_FILE = OUT / "stage1_final_test_results.json"


def main():
    # Prevent accidental repeated evaluation.
    if OUTPUT_FILE.exists():
        raise SystemExit(
            "Final test results already exist. "
            "Evaluation stopped to protect the test set."
        )

    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            "Validation results not found. Train Stage 1 first."
        )

    test_path = DATA / "test.csv"

    if not test_path.exists():
        raise FileNotFoundError("Stage 1 test.csv not found.")

    # Load the selected model and threshold from validation results.
    results = json.loads(
        RESULTS_FILE.read_text(encoding="utf-8")
    )

    selection = results["selection"]

    model_path = Path(selection["selected_model_path"])
    threshold = float(selection["selected_threshold"])

    if not model_path.exists():
        raise FileNotFoundError(
            f"Selected model not found: {model_path}"
        )

    # Load the untouched test set.
    test = pd.read_csv(test_path).fillna({"User Prompt": ""})

    y_true = test["label"].astype(int).to_numpy()

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Test set must contain both classes.")

    model = joblib.load(model_path)

    # The selected candidate is prompt-only TF-IDF.
    test_scores = model.predict_proba(
        test["User Prompt"].astype(str)
    )[:, 1]

    predictions = (test_scores >= threshold).astype(int)

    report = {
        "evaluation": "Final held-out Stage 1 test evaluation",
        "selected_model": selection["selected_candidate"],
        "model_path": str(model_path),
        "threshold_from_validation": threshold,
        "test_rows": len(test),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(
            classification_report(
                y_true,
                predictions,
                output_dict=True,
                zero_division=0,
            )["macro avg"]["f1-score"]
        ),
        "classification_report": classification_report(
            y_true,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ).tolist(),
        "pr_auc": float(
            average_precision_score(y_true, test_scores)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, test_scores)
        ),
        "test_used_for_model_selection": False,
    }

    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL STAGE 1 TEST RESULTS")
    print(json.dumps(report, indent=2))
    print(f"\nSaved to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
