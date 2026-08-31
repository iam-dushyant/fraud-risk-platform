from kfp import compiler, dsl


@dsl.component(base_image="python:3.12-slim")
def prepare() -> str:
    return "gs://placeholder-or-local-artifact/transactions.parquet"


@dsl.component(base_image="python:3.12-slim")
def train(data_uri: str) -> float:
    print(f"training input: {data_uri}")
    return 0.42


@dsl.component(base_image="python:3.12-slim")
def approve(pr_auc: float, minimum: float = 0.30) -> str:
    if pr_auc < minimum:
        raise RuntimeError(
            f"Candidate rejected: PR-AUC={pr_auc}"
        )
    return "approved"


@dsl.pipeline(name="fraud-training")
def fraud_pipeline():
    prepared = prepare()

    trained = train(
        data_uri=prepared.output
    )

    approve(
        pr_auc=trained.output
    )


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=fraud_pipeline,
        package_path="pipelines/fraud_pipeline.yaml",
    )