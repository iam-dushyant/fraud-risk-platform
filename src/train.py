import json
from src.model import best_device
from src.training_job import train_job

if __name__ == "__main__":
    metrics = train_job(
        data_path="data/transactions.csv",
        out_dir="artifacts/v1",
        epochs=30,
        device=str(best_device()),
        learning_rate=1e-3,
        hidden_width=64,
    )
    print(json.dumps(metrics, indent=2))