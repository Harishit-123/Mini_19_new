"""One-time held-out Stage 2 test evaluation.

This script evaluates the already-selected model once on the reserved test
partition. It does not tune thresholds or change the selected model.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

MODEL_PATH = Path("models/stage2/selected_model.joblib")
TEST_PATH = Path("data/processed/stage2/test.csv")
META_PATH = Path("models/stage2/stage2_model_metadata.json")
OUTPUT_PATH = Path("models/stage2/stage2_final_test_results.json")
FEATURES = ["I", "G", "S", "T", "C"]
LABELS = [0, 1, 2]
NAMES = ["ALLOW", "REVIEW", "BLOCK"]


def main():
    if OUTPUT_PATH.exists():
        raise SystemExit(
            f"Refusing to evaluate again: {OUTPUT_PATH} already exists. "
            "The held-out test is intended for one-time evaluation."
        )
    for path in (MODEL_PATH, TEST_PATH, META_PATH):
        if not path.exists():
            raise SystemExit(f"Required file is missing: {path}")

    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    if metadata.get("test_used_for_model_selection") is not False:
        raise SystemExit("Model metadata does not confirm test isolation.")

    test = pd.read_csv(TEST_PATH)
    required = set(FEATURES + ["label", "scenario_id"])
    missing = required - set(test.columns)
    if missing:
        raise SystemExit(f"Test partition is missing columns: {sorted(missing)}")

    X = test[FEATURES]
    y = test["label"].astype(int)
    if set(y.unique()) != set(LABELS):
        raise SystemExit("Test partition must contain all three policy classes.")
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise SystemExit("Test features must be finite values in [0, 1].")

    model = joblib.load(MODEL_PATH)
    if list(model.classes_) != LABELS:
        raise SystemExit(
            f"Unexpected model class order: {list(model.classes_)}; expected {LABELS}."
        )

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    report = classification_report(
        y, predictions, labels=LABELS, target_names=NAMES,
        output_dict=True, zero_division=0,
    )
    result = {
        "selected_model": metadata.get("selected_model"),
        "test_rows": int(len(test)),
        "test_scenario_groups": int(test["scenario_id"].nunique()),
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro")),
        "log_loss": float(log_loss(y, probabilities, labels=LABELS)),
        "classification_report": report,
        "confusion_matrix_labels": NAMES,
        "confusion_matrix": confusion_matrix(y, predictions, labels=LABELS).tolist(),
        "test_used_for_model_selection": False,
        "test_evaluated_once": True,
        "data_type": "synthetic_policy_dataset",
        "caveat": (
            "These metrics describe the reserved synthetic scenario partition; "
            "they do not establish real-world prompt-injection defense accuracy."
        ),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps({
        "selected_model": result["selected_model"],
        "test_rows": result["test_rows"],
        "test_scenario_groups": result["test_scenario_groups"],
        "accuracy": round(result["accuracy"], 4),
        "balanced_accuracy": round(result["balanced_accuracy"], 4),
        "macro_f1": round(result["macro_f1"], 4),
        "confusion_matrix_labels": NAMES,
        "confusion_matrix": result["confusion_matrix"],
        "saved_to": str(OUTPUT_PATH),
        "test_used_for_model_selection": False,
    }, indent=2))
    print("Held-out synthetic test evaluated. Do not rerun this script.")


if __name__ == "__main__":
    main()
