import pandas as pd
from src.data import FEATURES, TARGET

import torch
from src.model import FraudMLP
from src.training_job import FEATURES

import json

def test_training_schema():
    df = pd.read_csv("data/transactions.csv")
    assert set (FEATURES + [TARGET]).issubset(df.columns)
    assert df[FEATURES].isna().sum().sum() == 0
    assert 0 < df[TARGET].mean() < 0.10

def test_model_and_probability():
    m = FraudMLP(len(FEATURES)).eval()
    x = torch.zeros((4, len(FEATURES)))
    with torch.no_grad():
        p = torch.sigmoid(m(x))
    assert p.shape == (4, 1)
    assert torch.all((p >= 0) & (p <= 1))

def test_quality():
    meta = json.load(open("artifacts/v1/metadata.json"))
    assert meta["pr_auc"] >= 0.20