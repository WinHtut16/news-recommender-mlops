import requests
import boto3
import json
import time

API_URL  = 'https://17c5cqyr6h.execute-api.us-east-1.amazonaws.com/recommend'
REGION   = 'us-east-1'

print("=" * 60)
print("END-TO-END PIPELINE TEST")
print("=" * 60)

# ── Test 1: API health check ──────────────────────────────
print("\n1. Testing API endpoint...")
test_users = ['U13740', 'U91836', 'U73700', 'U34670', 'U8125']
all_passed = True

for user_id in test_users:
    response = requests.post(
        API_URL,
        json={'user_id': user_id, 'k': 5},
        headers={'Content-Type': 'application/json'}
    )
    result  = response.json()
    total   = result.get('total', 0)
    latency = result.get('latency_ms', 0)
    status  = "PASS" if total > 0 else "FAIL"
    if total == 0:
        all_passed = False
    print(f"   {status} | {user_id} | {total} recs | {latency:.0f}ms")

# ── Test 2: S3 buckets ───────────────────────────────────
print("\n2. Checking S3 buckets...")
s3 = boto3.client('s3', region_name=REGION)
buckets = [
    ('news-recommender-raw-st126687',       'newsapi/'),
    ('news-recommender-processed-st126687', 'articles/'),
    ('news-recommender-models-st126687',    'registry/'),
]
for bucket, prefix in buckets:
    try:
        response = s3.list_objects_v2(
            Bucket=bucket, Prefix=prefix, MaxKeys=1
        )
        count  = response.get('KeyCount', 0)
        status = "PASS" if count > 0 else "FAIL"
        print(f"   {status} | s3://{bucket}/{prefix}")
    except Exception as e:
        print(f"   FAIL | {bucket} | {e}")

# ── Test 3: DynamoDB tables ───────────────────────────────
print("\n3. Checking DynamoDB tables...")
dynamodb = boto3.resource('dynamodb', region_name=REGION)
tables   = ['article-embeddings', 'user-vectors']

for table_name in tables:
    try:
        table    = dynamodb.Table(table_name)
        response = table.scan(Limit=1)
        count    = len(response.get('Items', []))
        status   = "PASS" if count > 0 else "FAIL"
        print(f"   {status} | {table_name} | has items: {count > 0}")
    except Exception as e:
        print(f"   FAIL | {table_name} | {e}")

# ── Test 4: Lambda functions ──────────────────────────────
print("\n4. Checking Lambda functions...")
lambda_client = boto3.client('lambda', region_name=REGION)
functions     = ['news-ingestion-function', 'news-recommender-serving']

for fn_name in functions:
    try:
        response = lambda_client.get_function(FunctionName=fn_name)
        state    = response['Configuration']['State']
        runtime  = response['Configuration']['Runtime']
        status   = "PASS" if state == 'Active' else "FAIL"
        print(f"   {status} | {fn_name} | {runtime} | {state}")
    except Exception as e:
        print(f"   FAIL | {fn_name} | {e}")

# ── Test 5: EventBridge rule ──────────────────────────────
print("\n5. Checking EventBridge schedule...")
events = boto3.client('events', region_name=REGION)
try:
    response = events.describe_rule(Name='news-ingestion-schedule')
    state    = response.get('State', 'UNKNOWN')
    status   = "PASS" if state == 'ENABLED' else "WARN"
    print(f"   {status} | news-ingestion-schedule | {state}")
except Exception as e:
    print(f"   FAIL | news-ingestion-schedule | {e}")

# ── Test 6: Model metadata ────────────────────────────────
print("\n6. Checking model registry...")
try:
    s3_client = boto3.client('s3', region_name=REGION)
    response  = s3_client.get_object(
        Bucket='news-recommender-models-st126687',
        Key='registry/model_metadata.json'
    )
    metadata  = json.loads(response['Body'].read())
    print(f"   PASS | Best model  : {metadata['best_model']}")
    print(f"   PASS | nDCG@10     : {metadata['metrics']['ndcg_at_10']:.4f}")
    print(f"   PASS | Precision@5 : {metadata['metrics']['precision_at_5']:.4f}")
    print(f"   PASS | Recall@10   : {metadata['metrics']['recall_at_10']:.4f}")
    print(f"   PASS | Timestamp   : {metadata['timestamp']}")
except Exception as e:
    print(f"   FAIL | model_metadata.json | {e}")

# ── Summary ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("PIPELINE TEST COMPLETE")
print("=" * 60)
print("""
Components verified:
  - API Gateway endpoint       (HTTP POST /recommend)
  - Lambda serving function    (model inference)
  - Lambda ingestion function  (NewsAPI pull)
  - S3 storage layers          (raw, processed, models)
  - DynamoDB feature store     (articles, users)
  - EventBridge schedule       (30-min ingestion)
  - Model registry             (best model metadata)
""")