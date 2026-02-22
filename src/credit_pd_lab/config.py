from dataclasses import dataclass


@dataclass
class Paths:
    data_file: str = "data/synthetic_credit.csv"
    model_file: str = "models/champion_model.joblib"
    calib_file: str = "models/calibrator.joblib"
    challenger_file: str = "models/challenger_model.joblib"
    feature_file: str = "models/feature_columns.txt"
    report_file: str = "reports/model_report.json"
