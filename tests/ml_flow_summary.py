import mlflow

client     = mlflow.tracking.MlflowClient()
experiment = client.get_experiment_by_name('news-recommender')
runs       = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=['metrics.ndcg_at_10 DESC']
)

print("=" * 60)
print("MLFLOW EXPERIMENT SUMMARY")
print("=" * 60)
print(f"{'Model':<35} {'nDCG@10':>8} {'P@5':>8} {'R@10':>8}")
print("-" * 60)

for run in runs:
    name      = run.data.params.get('model_type', 'unknown')
    ndcg      = run.data.metrics.get('ndcg_at_10', 0)
    precision = run.data.metrics.get('precision_at_5', 0)
    recall    = run.data.metrics.get('recall_at_10', 0)
    marker    = " ← best" if run == runs[0] else ""
    print(f"{name:<35} {ndcg:>8.4f} {precision:>8.4f} {recall:>8.4f}{marker}")

print("-" * 60)
print(f"\nBest model deployed: {runs[0].data.params.get('model_type')}")
print(f"MLflow run ID      : {runs[0].info.run_id}")