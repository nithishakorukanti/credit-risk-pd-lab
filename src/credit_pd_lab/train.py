from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from credit_pd_lab.config import Paths
from credit_pd_lab.data_gen import generate_synthetic_credit_data

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None


def ensure_dirs() -> None:
    for p in ["data", "models", "reports"]:
        os.makedirs(p, exist_ok=True)


def train_models(df: pd.DataFrame) -> Tuple[object, object, Dict[str, float], list[str]]:
    features = [
        "age",
        "income",
        "utilization",
        "delinq_12m",
        "months_on_book",
        "bureau_score",
        "recent_support_tone",
    ]
    target = "defaulted"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)

    if XGBClassifier is not None:
        champion = XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=7,
        )
    else:
        champion = RandomForestClassifier(n_estimators=320, max_depth=8, random_state=7)

    challenger = LogisticRegression(max_iter=1200)

    champion.fit(X_train, y_train)
    challenger.fit(X_train, y_train)

    calibrator = CalibratedClassifierCV(champion, method="isotonic", cv=3)
    calibrator.fit(X_train, y_train)

    champion_prob = calibrator.predict_proba(X_test)[:, 1]
    challenger_prob = challenger.predict_proba(X_test)[:, 1]

    metrics = {
        "champion_auc": float(roc_auc_score(y_test, champion_prob)),
        "challenger_auc": float(roc_auc_score(y_test, challenger_prob)),
        "champion_brier": float(brier_score_loss(y_test, champion_prob)),
        "challenger_brier": float(brier_score_loss(y_test, challenger_prob)),
        "test_default_rate": float(y_test.mean()),
    }

    return calibrator, challenger, metrics, features


def run() -> None:
    ensure_dirs()
    paths = Paths()

    df = generate_synthetic_credit_data()
    df.to_csv(paths.data_file, index=False)

    champion, challenger, metrics, features = train_models(df)

    joblib.dump(champion, paths.model_file)
    joblib.dump(challenger, paths.challenger_file)

    with open(paths.feature_file, "w", encoding="utf-8") as f:
        f.write("\n".join(features))

    report = {
        "modeling_scope": "Consumer-level PD for underwriting and portfolio valuation",
        "metrics": metrics,
        "notes": [
            "Champion is calibrated for probability reliability.",
            "Challenger retained for governance and A/B simulation.",
            "LLM-like signal represented by recent_support_tone feature.",
        ],
    }
    with open(paths.report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Training complete.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
