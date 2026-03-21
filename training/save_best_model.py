import os
import json
import pickle
import boto3
import mlflow
import hashlib
from datetime import datetime

# ── config ───────────────────────────────────────────────
MODEL_BUCKET      = 'news-recommender-models-st126687'
MLFLOW_EXPERIMENT = 'news-recommender'

# ── find best run by ndcg_at_10 ──────────────────────────
print("Finding best model from MLflow...")
client     = mlflow.tracking.MlflowClient()
experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=['metrics.ndcg_at_10 DESC']
)

best_run        = runs[0]
best_model_name = best_run.data.params.get('model_type')
best_ndcg       = best_run.data.metrics.get('ndcg_at_10', 0)
best_precision  = best_run.data.metrics.get('precision_at_5', 0)
best_recall     = best_run.data.metrics.get('recall_at_10', 0)

print(f"Best model  : {best_model_name}")
print(f"nDCG@10     : {best_ndcg:.4f}")
print(f"Precision@5 : {best_precision:.4f}")
print(f"Recall@10   : {best_recall:.4f}")

# map model type to local pkl file
model_file_map = {
    'popularity_baseline':      'model_popularity.pkl',
    'svd_matrix_factorisation': 'model_svd.pkl',
    'knn_content_based':        'model_knn.pkl',
}

best_model_file = model_file_map.get(best_model_name, 'model_svd.pkl')

# ── upload best model to S3 ──────────────────────────────
s3        = boto3.client('s3', region_name='us-east-1')
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

model_key = f'registry/best_model_{timestamp}.pkl'
s3.upload_file(best_model_file, MODEL_BUCKET, model_key)
print(f"\nBest model uploaded to s3://{MODEL_BUCKET}/{model_key}")

# also save as latest so Lambda always knows where to look
s3.upload_file(best_model_file, MODEL_BUCKET, 'registry/latest_model.pkl')
print("Also saved as registry/latest_model.pkl")

# upload all three models as backups
for name, file in model_file_map.items():
    if os.path.exists(file):
        s3.upload_file(file, MODEL_BUCKET, f'registry/all/{name}.pkl')
        print(f"Backup uploaded: {name}")

# ── data versioning ───────────────────────────────────────
# generate unique hash from MLflow run ID + timestamp
# this fingerprints exactly which training run produced this model
# if you retrain next week the hash will be different
train_size   = int(best_run.data.params.get('train_size', 0))
data_version = hashlib.md5(
    f"{best_run.info.run_id}_{timestamp}".encode()
).hexdigest()[:8]

print(f"Data version: {data_version}")

# ── save metadata ─────────────────────────────────────────
metadata = {
    'best_model':   best_model_name,
    'model_file':   model_key,
    'timestamp':    timestamp,
    'data_version': data_version,
    'training_stats': {
        'train_interactions': train_size,
        'mlflow_run_id':      best_run.info.run_id,
        'experiment':         MLFLOW_EXPERIMENT,
    },
    'metrics': {
        'ndcg_at_10':     best_ndcg,
        'precision_at_5': best_precision,
        'recall_at_10':   best_recall,
    },
    'mlflow_run_id': best_run.info.run_id
}

with open('model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

s3.upload_file(
    'model_metadata.json',
    MODEL_BUCKET,
    'registry/model_metadata.json'
)
print("\nModel metadata saved.")
print(f"Phase 5 complete. Best model is in S3 ready for serving.")

# ── FUTURE WORK: Automated Retraining Trigger ────────────
#
# To implement automated weekly retraining, add this
# EventBridge rule via AWS CLI or CloudFormation:
#
# aws events put-rule \
#   --name "news-recommender-weekly-retrain" \
#   --schedule-expression "rate(7 days)" \
#   --state ENABLED
#
# aws events put-targets \
#   --rule "news-recommender-weekly-retrain" \
#   --targets '[{
#     "Id": "retrain-trigger",
#     "Arn": "arn:aws:lambda:us-east-1:ACCOUNT_ID:function:news-retrain-trigger",
#     "Input": "{\"action\": \"retrain\"}"
#   }]'
#
# The retrain Lambda would:
#   1. Download latest processed Parquet from S3
#   2. Run prepare_training_data.py logic
#   3. Run train_models.py logic
#   4. Run save_best_model.py logic
#   5. Upload new latest_model.pkl to S3
#   6. Log new data_version to model_metadata.json
#
# This ensures the model stays fresh as NewsAPI accumulates
# more articles and user behaviour shifts over time.
# Automated retraining is the standard MLOps pattern for
# production recommendation systems.
#
# The data_version hash already supports this — each retrain
# produces a unique fingerprint traceable back to its
# training run, enabling full model lineage tracking.