"""Train Stage 2 multiclass models with scenario-grouped partitions.

Validation macro-F1 selects the model. The test partition is saved but not
loaded for model selection or evaluated by this script.
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, log_loss)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

DATA = Path("data/synthetic/context_actions.jsonl")
OUT = Path("models/stage2")
SPLITS = Path("data/processed/stage2")
COLS = ["I", "G", "S", "T", "C"]
NAMES = ["ALLOW", "REVIEW", "BLOCK"]
SEED = 2027

def load_data():
    if not DATA.exists():
        raise SystemExit("Generate Stage 2 data first.")
    rows = [json.loads(x) for x in DATA.read_text(encoding="utf-8").splitlines() if x.strip()]
    df = pd.DataFrame([
        {**{k:r["features"][k] for k in COLS},
         "label":int(r["label"]), "scenario_id":r["scenario_id"]}
        for r in rows
    ])
    if df.empty or set(df.label.unique()) != {0,1,2}:
        raise SystemExit("Dataset must contain rows from all labels 0, 1 and 2.")
    values = df[COLS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise SystemExit("Features must be finite values in [0, 1].")
    return df

def split_data(df):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    trainval_idx, test_idx = next(outer.split(df[COLS], df.label, df.scenario_id))
    tv = df.iloc[trainval_idx].reset_index(drop=True)
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED+1)
    train_idx, val_idx = next(inner.split(tv[COLS], tv.label, tv.scenario_id))
    parts = {
        "train":tv.iloc[train_idx].copy(),
        "validation":tv.iloc[val_idx].copy(),
        "test":df.iloc[test_idx].copy()
    }
    groups = {k:set(v.scenario_id) for k,v in parts.items()}
    if (groups["train"] & groups["validation"] or
        groups["train"] & groups["test"] or
        groups["validation"] & groups["test"]):
        raise RuntimeError("Scenario leakage across partitions.")
    for name, part in parts.items():
        if set(part.label.unique()) != {0,1,2}:
            raise RuntimeError(f"{name} split misses a class; add scenario groups.")
    return parts

def models():
    return {
        "logistic_regression": LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=3,
            class_weight="balanced", random_state=SEED, n_jobs=-1),
        "xgboost": XGBClassifier(
            n_estimators=180, max_depth=3, learning_rate=.04,
            subsample=.85, colsample_bytree=.9, reg_lambda=5,
            objective="multi:softprob", num_class=3,
            eval_metric="mlogloss", random_state=SEED, n_jobs=4)
    }

def main():
    df = load_data()
    parts = split_data(df)
    SPLITS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_csv(SPLITS / f"{name}.csv", index=False)

    train, val = parts["train"], parts["validation"]
    weights = compute_sample_weight("balanced", train.label)
    results, fitted = {}, {}
    for name, model in models().items():
        if name == "xgboost":
            model.fit(train[COLS], train.label, sample_weight=weights)
        else:
            model.fit(train[COLS], train.label)
        pred = model.predict(val[COLS])
        prob = model.predict_proba(val[COLS])
        results[name] = {
            "validation_accuracy":float(accuracy_score(val.label, pred)),
            "validation_balanced_accuracy":float(balanced_accuracy_score(val.label, pred)),
            "validation_macro_f1":float(f1_score(val.label, pred, average="macro")),
            "validation_log_loss":float(log_loss(val.label, prob, labels=[0,1,2])),
            "classification_report":classification_report(
                val.label, pred, labels=[0,1,2], target_names=NAMES,
                output_dict=True, zero_division=0),
            "confusion_matrix":confusion_matrix(val.label, pred, labels=[0,1,2]).tolist()
        }
        fitted[name] = model
        joblib.dump(model, OUT / f"{name}.joblib")

    selected = max(results, key=lambda n:results[n]["validation_macro_f1"])
    joblib.dump(fitted[selected], OUT / "selected_model.joblib")
    metadata = {
        "selected_model":selected, "feature_order":COLS,
        "label_map":{"0":"ALLOW","1":"REVIEW","2":"BLOCK"},
        "selection_metric":"validation_macro_f1",
        "scenario_grouped":True, "seed":SEED,
        "test_used_for_model_selection":False,
        "synthetic_policy_data":True
    }
    (OUT / "stage2_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    (OUT / "validation_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({
        "total_rows":len(df),
        "scenario_groups":int(df.scenario_id.nunique()),
        "partition_rows":{k:len(v) for k,v in parts.items()},
        "selected_model":selected,
        "validation_macro_f1":results[selected]["validation_macro_f1"],
        "test_evaluated":False
    }, indent=2))
    print("Test split is reserved; it was not evaluated.")

if __name__ == "__main__":
    main()
