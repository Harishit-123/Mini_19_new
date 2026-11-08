
"""Train Stage 1 candidates and select using validation data only."""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)

from xgboost import XGBClassifier


DATA = Path("data/processed/stage1")
OUT = Path("models/stage1")
SEED = 42


def calculate_metrics(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(np.mean(predictions == y_true)),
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
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def select_threshold(y_true, scores):
    """Choose threshold using validation macro F1 only."""

    precision, recall, thresholds = precision_recall_curve(
        y_true, scores
    )

    if len(thresholds) == 0:
        return 0.5

    # The final precision/recall point has no corresponding threshold.
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))
    return float(thresholds[best_index])


def evaluate_validation(y_true, scores):
    threshold = select_threshold(y_true, scores)
    return calculate_metrics(y_true, scores, threshold)


def main():
    train_path = DATA / "train.csv"
    val_path = DATA / "validation.csv"

    if not train_path.exists() or not val_path.exists():
        raise SystemExit(
            "Run python -m data_pipeline.prepare_stage1 first."
        )

    train = pd.read_csv(train_path).fillna(
        {"System Prompt": "", "User Prompt": "", "context_text": ""}
    )
    val = pd.read_csv(val_path).fillna(
        {"System Prompt": "", "User Prompt": "", "context_text": ""}
    )

    OUT.mkdir(parents=True, exist_ok=True)

    results = {}
    candidates = []

    # Candidate 1 and 2: TF-IDF + Logistic Regression
    for mode, column in [
        ("prompt_only", "User Prompt"),
        ("context_aware", "context_text"),
    ]:
        print(f"\nTraining TF-IDF: {mode}")

        model = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=250000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=2.0,
                    random_state=SEED,
                ),
            ),
        ])

        model.fit(train[column].astype(str), train["label"])
        val_scores = model.predict_proba(
            val[column].astype(str)
        )[:, 1]

        validation_metrics = evaluate_validation(
            val["label"].to_numpy(), val_scores
        )

        model_path = OUT / f"{mode}_tfidf_logreg.joblib"
        joblib.dump(model, model_path)

        results[mode + "_tfidf"] = {
            "model": "TF-IDF + Logistic Regression",
            "input_mode": mode,
            "validation": validation_metrics,
            "model_path": str(model_path),
        }

        candidates.append({
            "name": mode + "_tfidf",
            "macro_f1": validation_metrics["macro_f1"],
            "model_path": str(model_path),
            "threshold": validation_metrics["threshold"],
        })

    # Candidate 3 and 4: MiniLM embeddings + XGBoost
    try:
        from sentence_transformers import SentenceTransformer

        print("\nLoading MiniLM...")
        embedder = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        for mode, column in [
            ("prompt_only", "User Prompt"),
            ("context_aware", "context_text"),
        ]:
            print(f"\nEncoding MiniLM: {mode}")

            x_train = embedder.encode(
                train[column].astype(str).tolist(),
                batch_size=32,
                show_progress_bar=True,
                convert_to_numpy=True,
            )

            x_val = embedder.encode(
                val[column].astype(str).tolist(),
                batch_size=32,
                show_progress_bar=True,
                convert_to_numpy=True,
            )

            model = XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=5,
                min_child_weight=3,
                eval_metric="logloss",
                n_jobs=4,
                random_state=SEED,
            )

            model.fit(x_train, train["label"])
            val_scores = model.predict_proba(x_val)[:, 1]

            validation_metrics = evaluate_validation(
                val["label"].to_numpy(), val_scores
            )

            model_path = OUT / f"{mode}_minilm_xgboost.joblib"
            joblib.dump(model, model_path)

            results[mode + "_minilm"] = {
                "model": "MiniLM embeddings + XGBoost",
                "input_mode": mode,
                "validation": validation_metrics,
                "model_path": str(model_path),
            }

            candidates.append({
                "name": mode + "_minilm",
                "macro_f1": validation_metrics["macro_f1"],
                "model_path": str(model_path),
                "threshold": validation_metrics["threshold"],
            })

        embedder.save(str(OUT / "minilm_embedder"))

    except Exception as exc:
        results["embedding_candidates_error"] = repr(exc)
        warnings.warn(
            "MiniLM candidates failed. TF-IDF candidates remain available: "
            + str(exc)
        )

    if not candidates:
        raise RuntimeError("No Stage 1 model trained successfully.")

    # Select using validation macro F1 only.
    selected = max(candidates, key=lambda item: item["macro_f1"])

    results["selection"] = {
        "criterion": "Highest validation macro F1",
        "selected_candidate": selected["name"],
        "selected_model_path": selected["model_path"],
        "selected_threshold": selected["threshold"],
        "test_set_used": False,
    }

    results_path = OUT / "stage1_validation_results.json"
    results_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nVALIDATION-ONLY RESULTS")
    print(json.dumps(results, indent=2))
    print("\nSelected candidate:", selected["name"])
    print("Selected threshold:", selected["threshold"])
    print("\nTest data was not loaded or evaluated.")


if __name__ == "__main__":
    main()
