# Klarna Credit Risk PD Lab

PoC project aligned to `Senior Data Scientist - Credit`.

## What this demonstrates
- Consumer-level PD modeling (champion/challenger)
- Calibration workflow for underwriting-ready probability outputs
- Slice-level fairness monitoring
- Explainability artifacts (feature importance + SHAP when available)
- Loan-level economics simulation
- Real-time scoring API for production-style inference

## Stack
- Python, pandas, numpy, scikit-learn
- xgboost (optional), shap (optional), mlflow (optional)
- FastAPI + Uvicorn for real-time scoring API

## Project structure
- `src/credit_pd_lab/data_gen.py` synthetic + bureau-like feature generation
- `src/credit_pd_lab/train.py` training, calibration, champion/challenger and reports
- `src/credit_pd_lab/explain.py` explainability artifacts
- `src/credit_pd_lab/evaluate.py` fairness slices and portfolio metrics
- `api/app.py` inference API

## Quick start
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python src/credit_pd_lab/train.py
python src/credit_pd_lab/explain.py
python src/credit_pd_lab/evaluate.py
uvicorn api.app:app --reload --port 8090
```

## API usage
`POST /score`
```json
{
  "age": 32,
  "income": 52000,
  "utilization": 0.64,
  "delinq_12m": 1,
  "months_on_book": 24,
  "bureau_score": 635,
  "recent_support_tone": -0.2
}
```

## Notes
- For simplicity, this lab trains on synthetic data. In production, swap in real bureau + behavioral features and governance checks.
- SHAP and XGBoost are optional and the code has safe fallbacks if unavailable.
