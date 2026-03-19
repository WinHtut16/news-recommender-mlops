import os
import tempfile
import boto3
import pandas as pd
import json
from decimal import Decimal

# ── config ───────────────────────────────────────────────
PROC_BUCKET = 'news-recommender-processed-st126687'
RAW_BUCKET = 'news-recommender-raw-st126687'
DYNAMO_TABLE = 'user-vectors'
tmp_dir = tempfile.gettempdir()

# ── read user vectors Parquet from S3 ────────────────────
print("Reading user vectors from S3...")
s3 = boto3.client('s3', region_name='us-east-1')

response = s3.list_objects_v2(
    Bucket=PROC_BUCKET,
    Prefix='users/vectors/'
)

parquet_files = [
    obj['Key'] for obj in response.get('Contents', [])
    if obj['Key'].endswith('.parquet')
]

dfs = []
for key in parquet_files:
    local_path = os.path.join(tmp_dir, f'vectors_{key.split("/")[-1]}')
    s3.download_file(PROC_BUCKET, key, local_path)
    df = pd.read_parquet(local_path)
    dfs.append(df)

vectors_df = pd.concat(dfs, ignore_index=True)
print(f"User vectors loaded: {len(vectors_df)} users")
print(f"Columns: {list(vectors_df.columns)}")

# ── read simulated logs ──────────────────────────────────
print("Reading simulated logs...")
response2 = s3.list_objects_v2(
    Bucket=RAW_BUCKET,
    Prefix='user-logs/'
)

logs = []
for obj in response2.get('Contents', []):
    if obj['Key'].endswith('.json'):
        resp = s3.get_object(
            Bucket=RAW_BUCKET,
            Key=obj['Key']
        )
        logs.extend(json.loads(resp['Body'].read()))

logs_df = pd.DataFrame(logs)
print(f"Logs loaded: {len(logs_df)} interactions")

# get last 10 clicked articles per user
recent_clicks = (
    logs_df[logs_df['action'] == 'click']
    .sort_values('timestamp', ascending=False)
    .groupby('user_id')['article_id']
    .apply(lambda x: list(x.head(10)))
    .reset_index()
    .rename(columns={'article_id': 'recent_clicks'})
)

# ── merge vectors with recent clicks ─────────────────────
merged = vectors_df.merge(recent_clicks, on='user_id', how='left')
merged['recent_clicks'] = merged['recent_clicks'].apply(
    lambda x: x if isinstance(x, list) else []
)

# ── write to DynamoDB ────────────────────────────────────
print("Writing user vectors to DynamoDB...")
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table(DYNAMO_TABLE)

category_cols = [
    'business', 'entertainment',
    'technology', 'health', 'science'
]

success_count = 0
error_count = 0

with table.batch_writer() as batch:
    for _, row in merged.iterrows():
        try:
            # build category preference dict
            category_prefs = {}
            for col in category_cols:
                if col in row and pd.notna(row[col]):
                    category_prefs[col] = Decimal(
                        str(int(row[col]))
                    )
                else:
                    category_prefs[col] = Decimal('0')

            # find top category
            top_category = max(
                category_prefs,
                key=lambda k: category_prefs[k]
            )

            item = {
                'user_id': str(row['user_id']),
                'category_preferences': category_prefs,
                'top_category': top_category,
                'recent_clicks': row['recent_clicks'],
                'total_clicks': Decimal(str(
                    sum(int(v) for v in category_prefs.values())
                ))
            }

            batch.put_item(Item=item)
            success_count += 1

        except Exception as e:
            error_count += 1
            print(f"Error: {e}")
            continue

print(f"Written {success_count} user vectors to DynamoDB.")
print(f"Errors: {error_count}")
print("Phase 4 user vectors complete.")