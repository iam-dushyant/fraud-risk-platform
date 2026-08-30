import time, numpy as np, coremltools as ct

x = {"features": np.zeros((1, 8), dtype=np.float32)}
configs = [
    ("cpu-only", ct.ComputeUnit.CPU_ONLY),
    ("cpu-gpu", ct.ComputeUnit.CPU_AND_GPU),
    ("all", ct.ComputeUnit.ALL),
]

for name, cu in configs:
    model = ct.models.MLModel("artifacts/v1/FraudRisk.mlpackage", compute_units=cu)
    for _ in range(10): model.predict(x)
    samples = []
    for _ in range(100):
        t = time.perf_counter()
        model.predict(x)
        samples.append((time.perf_counter()-t) * 1000)
    print(name, "p50_ms=", round(float(np.percentile(samples, 50)), 3),
          "p95_ms=", round(float(np.percentile(samples, 95)), 3))
