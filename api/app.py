from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Credit PD Real-time API", version="0.1.0")

ROOT = Path(__file__).resolve().parents[1]
MODEL = joblib.load(ROOT / "models" / "champion_model.joblib")
FEATURES = [
    line.strip()
    for line in (ROOT / "models" / "feature_columns.txt").read_text(encoding="utf-8").splitlines()
    if line.strip()
]


class ScoreRequest(BaseModel):
    age: int = Field(ge=18, le=100)
    income: float = Field(gt=0)
    utilization: float = Field(ge=0, le=1)
    delinq_12m: int = Field(ge=0)
    months_on_book: int = Field(ge=0)
    bureau_score: int = Field(ge=300, le=900)
    recent_support_tone: float = Field(ge=-2.5, le=2.5)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": "champion_pd"}


@app.post("/score")
def score(req: ScoreRequest) -> dict:
    row = pd.DataFrame([req.model_dump()])[FEATURES]
    pd_prob = float(MODEL.predict_proba(row)[:, 1][0])
    decision = "approve" if pd_prob < 0.35 else "review"
    return {"pd": round(pd_prob, 6), "decision": decision}
