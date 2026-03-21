import json
import random
import boto3
import pandas as pd
import os
import tempfile

# ── config ───────────────────────────────────────────────
RAW_BUCKET  = 'news-recommender-raw-st126687'
PROC_BUCKET = 'news-recommender-processed-st126687'
NUM_INTERACTIONS = 2000
random.seed(42)

s3      = boto3.client('s3', region_name='us-east-1')
tmp_dir = tempfile.gettempdir()

# ── load real MIND article IDs from DynamoDB ─────────────
print("Loading real MIND article IDs...")
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table    = dynamodb.Table('article-embeddings')

article_items = []
scan_kwargs   = {}
while True:
    response = table.scan(
        ProjectionExpression='article_id, category',
        **scan_kwargs
    )
    article_items.extend(response['Items'])
    if 'LastEvaluatedKey' not in response:
        break
    scan_kwargs['ExclusiveStartKey'] = response['LastEvaluatedKey']

print(f"Loaded {len(article_items)} articles from DynamoDB")

# build list of (article_id, category) tuples
articles = [
    (item['article_id'], item.get('category', 'general'))
    for item in article_items
    if str(item['article_id']).startswith('N')
]
print(f"MIND format articles: {len(articles)}")

# ── load real MIND user IDs from behaviors ────────────────
print("Loading real MIND user IDs from S3...")
response = s3.list_objects_v2(
    Bucket=RAW_BUCKET,
    Prefix='mind/behaviors/'
)

user_ids = set()
for obj in response.get('Contents', []):
    key      = obj['Key']
    filename = key.split('/')[-1]
    if not filename:  # skip folder-like keys
        continue
    local_path = os.path.join(tmp_dir, filename)
    s3.download_file(RAW_BUCKET, key, local_path)
    df = pd.read_csv(
        local_path,
        sep='\t',
        header=None,
        names=['impression_id', 'user_id', 'time', 'history', 'impressions'],
        usecols=['user_id']
    )
    user_ids.update(df['user_id'].dropna().tolist())

user_ids = list(user_ids)[:500]
print(f"Loaded {len(user_ids)} real MIND user IDs")

# ── generate realistic interactions ──────────────────────
print("Generating interactions...")
from datetime import datetime, timedelta, timezone

interactions = []
base_time    = datetime.now(timezone.utc)

for i in range(NUM_INTERACTIONS):
    user_id    = random.choice(user_ids)
    article_id, category = random.choice(articles)
    action     = random.choices(
        ['click', 'view', 'skip'],
        weights=[0.4, 0.4, 0.2]
    )[0]
    timestamp = base_time - timedelta(
        minutes=random.randint(0, 60 * 24 * 30)
    )

    interactions.append({
        'user_id':    str(user_id),
        'article_id': str(article_id),
        'category':   category,
        'action':     action,
        'timestamp':  timestamp.isoformat(),
        'session_id': f'session_{random.randint(1000, 9999)}'
    })

interactions.sort(key=lambda x: x['timestamp'])
print(f"Generated {len(interactions)} interactions")
print(f"Sample: {interactions[0]}")

# ── save locally and upload to S3 ────────────────────────
with open('simulated_user_logs_v2.json', 'w') as f:
    json.dump(interactions, f, indent=2)
print("Saved locally as simulated_user_logs_v2.json")

s3.upload_file(
    'simulated_user_logs_v2.json',
    RAW_BUCKET,
    'user-logs/simulated_user_logs_v2.json'
)
print("Uploaded to S3.")

# verify
clicks = [i for i in interactions if i['action'] == 'click']
print(f"\nSummary:")
print(f"  Total interactions : {len(interactions)}")
print(f"  Click interactions : {len(clicks)}")
print(f"  Unique users       : {len(set(i['user_id'] for i in interactions))}")
print(f"  Unique articles    : {len(set(i['article_id'] for i in interactions))}")
print(f"  Sample user_id     : {interactions[0]['user_id']}")
print(f"  Sample article_id  : {interactions[0]['article_id']}")