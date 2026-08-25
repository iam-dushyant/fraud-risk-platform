from pathlib import Path
import json, time, hashlib
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from src.data import FEATURES, TARGET
from src.model import FraudMLP, best_device

torch.manual_seed(42)
np.random.seed(42)
device = best_device()
df = pd.read_csv("data/transactions.csv")
X = df[FEATURES].to_numpy(np.float32)
y = df[TARGET].to_numpy(np.float32)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, 
                                                    stratify=y)

scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train).astype("float32")
X_test = scaler.transform(X_test).astype("float32")

model = FraudMLP(len(FEATURES)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
pos_weight = torch.tensor([(len(y_train) - y_train.sum())/y_train.sum()], device=device)
loss_func = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

xb = torch.tensor(X_train, device=device)
yb = torch.tensor(y_train, device=device).unsqueeze(1)
start = time.perf_counter()
for epoch in range(30):
    model.train()
    opt.zero_grad()
    loss = loss_func(model(xb), yb)
    loss.backward()
    opt.step()

elapsed = time.perf_counter() - start
model.eval()
with torch.no_grad():
    probs = torch.sigmoid(model(torch.tensor(X_test, device=device))).cpu().numpy().ravel()

out = Path("artifacts/v1"); out.mkdir(parents=True, exist_ok=True)
torch.save({
    "state_dict": model.cpu().state_dict(),
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "features": FEATURES,
}, out/"model.pt")
sha = hashlib.sha256((out/"model.pt").read_bytes()).hexdigest()
meta = {
    "version": "v1", "device": str(device), "rows": len(df),
    "pr_auc": float(average_precision_score(y_test, probs)),
    "roc_auc": float(roc_auc_score(y_test, probs)),
    "train_seconds": elapsed, "sha256": sha
}
(out/"metadata.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))