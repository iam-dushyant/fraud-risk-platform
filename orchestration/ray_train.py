import ray

from src.training_job import train_job

ray.init()

@ray.remote
def score_config(lr: float, width: int):
    return train_job(
        data_path="data/transactions.csv",
        out_dir=f"artifacts/ray/lr-{lr}-w-{width}",
        epochs=8,
        device="cpu",
        learning_rate=lr,
        hidden_width=width,
    )

jobs = [
    score_config.remote(1e-3, 32),
    score_config.remote(5e-4, 64),
    score_config.remote(2e-3, 64),
]

results = ray.get(jobs)

for result in results:
    print(result)

ray.shutdown()