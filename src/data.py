from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [
    "amount", "merchant_risk", "country_risk", "device_risk",
    "account_age_days", "txns_1h", "declines_24h", "distance_from_home_km"
]

TARGET = "is_fraud"

def make_dataset(n=30000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "amount": rng.lognormal(3.4, 1.0, n),
        "merchant_risk": rng.beta(2, 6, n),
        "country_risk": rng.beta(1.5, 8, n),
        "device_risk": rng.beta(2, 5, n),
        "account_age_days": rng.integers(1, 4000, n),
        "txns_1h": rng.poisson(1.2, n),
        "declines_24h": rng.poisson(0.35, n),
        "distance_from_home_km": rng.exponential(25, n),
    })

    score = (
        0.010 * df["amount"] + 2.0 * df["merchant_risk"]
        + 2.2 * df["device_risk"] + 1.5 * df["country_risk"]
        + 0.30 * df["txns_1h"] + 0.55 * df["declines_24h"]
        + 0.006 * df["distance_from_home_km"]
        - 0.00015 * df["account_age_days"]
    )
    p = 1 / (1 + np.exp(-(score - 6.4)))
    df[TARGET] = rng.binomial(1, p)
    return df

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    df = make_dataset()
    df.to_csv("data/transactions.csv")
    print(df[TARGET].value_counts(normalize=True))