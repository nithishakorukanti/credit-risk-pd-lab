import numpy as np
import pandas as pd


def generate_synthetic_credit_data(n_rows: int = 25000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 75, n_rows)
    income = rng.normal(45000, 18000, n_rows).clip(10000, 200000)
    utilization = rng.beta(2.2, 2.5, n_rows)
    delinq_12m = rng.poisson(0.5, n_rows).clip(0, 7)
    months_on_book = rng.integers(1, 180, n_rows)
    bureau_score = rng.normal(650, 70, n_rows).clip(300, 850)

    # Simulates LLM-extracted sentiment/intent signal from customer communications.
    recent_support_tone = rng.normal(0.0, 0.8, n_rows).clip(-2.0, 2.0)

    # Proxy segments for fairness checks.
    age_segment = pd.cut(age, bins=[17, 24, 34, 49, 74], labels=["18-24", "25-34", "35-49", "50+"])

    raw_logit = (
        -2.6
        + 1.9 * utilization
        + 0.28 * delinq_12m
        - 0.0035 * (bureau_score - 650)
        - 0.000004 * (income - 45000)
        - 0.004 * (months_on_book - 24)
        - 0.22 * recent_support_tone
        + 0.12 * (age < 23)
    )

    pd_true = 1 / (1 + np.exp(-raw_logit))
    defaulted = rng.binomial(1, pd_true)

    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "utilization": utilization,
            "delinq_12m": delinq_12m,
            "months_on_book": months_on_book,
            "bureau_score": bureau_score,
            "recent_support_tone": recent_support_tone,
            "age_segment": age_segment.astype(str),
            "defaulted": defaulted,
        }
    )
    return df
