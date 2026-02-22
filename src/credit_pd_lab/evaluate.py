from __future__ import annotations

import json

import joblib
import pandas as pd

from credit_pd_lab.config import Paths


def run() -> None:
    paths = Paths()
    model = joblib.load(paths.model_file)
    df = pd.read_csv(paths.data_file)

    with open(paths.feature_file, "r", encoding="utf-8") as f:
        features = [line.strip() for line in f if line.strip()]

    probs = model.predict_proba(df[features])[:, 1]
    df_eval = df.copy()
    df_eval["pd_pred"] = probs

    segment_stats = (
        df_eval.groupby("age_segment")
        .agg(default_rate=("defaulted", "mean"), pred_pd=("pd_pred", "mean"), rows=("defaulted", "size"))
        .reset_index()
    )

    lgd = 0.62
    ead = 1400.0
    df_eval["expected_loss"] = df_eval["pd_pred"] * lgd * ead

    econ = {
        "portfolio_expected_loss_total": float(df_eval["expected_loss"].sum()),
        "portfolio_expected_loss_avg": float(df_eval["expected_loss"].mean()),
        "approval_rate_at_pd_0_35": float((df_eval["pd_pred"] < 0.35).mean()),
    }

    report = {
        "fairness_proxy_by_age_segment": segment_stats.to_dict(orient="records"),
        "economics": econ,
    }

    with open("reports/evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Evaluation report written to reports/evaluation_report.json")


if __name__ == "__main__":
    run()
