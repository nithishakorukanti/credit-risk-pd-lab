from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from credit_pd_lab.config import Paths

try:
    import shap
except Exception:
    shap = None


def run() -> None:
    paths = Paths()
    model = joblib.load(paths.model_file)
    df = pd.read_csv(paths.data_file)

    with open(paths.feature_file, "r", encoding="utf-8") as f:
        features = [line.strip() for line in f if line.strip()]

    X = df[features]
    y = df["defaulted"]

    perm = permutation_importance(model, X, y, n_repeats=5, random_state=10)
    order = np.argsort(perm.importances_mean)[::-1]
    top_features = [{"feature": features[i], "importance": float(perm.importances_mean[i])} for i in order[:10]]

    report = {"permutation_importance_top10": top_features}

    if shap is not None:
        try:
            sample = X.sample(min(len(X), 600), random_state=13)
            explainer = shap.Explainer(model.predict_proba, sample)
            shap_values = explainer(sample)
            mean_abs = np.abs(shap_values.values[:, :, 1]).mean(axis=0)
            shap_rank = np.argsort(mean_abs)[::-1]
            report["shap_top10"] = [
                {"feature": features[i], "mean_abs_shap": float(mean_abs[i])} for i in shap_rank[:10]
            ]
        except Exception as exc:
            report["shap_note"] = f"SHAP skipped due to runtime issue: {exc}"
    else:
        report["shap_note"] = "SHAP not installed; permutation importance provided."

    with open("reports/explainability_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Explainability report written to reports/explainability_report.json")


if __name__ == "__main__":
    run()
