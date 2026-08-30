from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, TARGET
from src.model import FraudMLP

def train_job(
        data_path: str,
        out_dir: str,
        epochs: int = 20,
        device: str = "cpu",
        learning_rate: float = 1e-3,
        hidden_width: int = 64,
):
    torch.manual_seed(42)
    np.random.seed(42)

    torch_device = torch.device(device)
    df = pd.read_csv(data_path)

    X = df[FEATURES].to_numpy(np.float32)
    y = df[TARGET].to_numpy(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train).astype("float32")
    X_test = scaler.transform(X_test).astype("float32")

    model = FraudMLP(
        n_features = len(FEATURES),
        hidden_width = hidden_width
    ).to(torch_device)

    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr = learning_rate,
    )

    positives = y_train.sum()
    negatives = len(y_train) - positives
    pos_weight = torch.tensor(
        [negatives / positives],
        dtype = torch.float32,
        device=torch_device,
    )
    loss_func = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    Xb = torch.tensor(X_train, dtype=torch.float32, device=torch_device)
    yb = torch.tensor(y_train, dtype=torch.float32, device=torch_device).view(-1, 1)

    start = time. perf_counter()

    for _ in range(epochs):
        model.train()
        optimiser.zero_grad()
        loss = loss_func(model(Xb), yb)
        loss.backward()
        optimiser.step()

    train_seconds = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        probs = (
            torch.sigmoid(
                model(torch.tensor(X_test, dtype=torch.float32, device=torch_device))
            )
            .cpu()
            .numpy()
            .ravel()
        )

    pr_auc = float(average_precision_score(y_test, probs))
    roc_auc = float(roc_auc_score(y_test, probs))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.pt"

    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "features": FEATURES,
            "hidden_width": hidden_width,
        },
        model_path,
    )

    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

    metadata = {
        "device": device,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "hidden_width": hidden_width,
        "rows": len(df),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "train_seconds": train_seconds,
        "sha256": sha256
    }

    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "artifact_dir": str(out),
    }