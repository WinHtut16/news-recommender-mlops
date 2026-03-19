import os
import tempfile
import boto3
import pandas as pd
import json
import numpy as np
from decimal import Decimal
from sentence_transformers import SentenceTransformer

# ── config ───────────────────────────────────────────────
PROC_BUCKET = 'news-recommender-processed-st126687'
ARTICLES_PREFIX = 'articles/'
DYNAMO_TABLE = 'article-embeddings'
tmp_dir = tempfile.gettempdir()

# ── load model ───────────────────────────────────────────
print("Loading sentence-transformers model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded.")

# ── read Parquet from S3 ─────────────────────────────────
print("Reading articles from S3...")
s3 = boto3.client('s3', region_name='us-east-1')

response = s3.list_objects_v2(
    Bucket=PROC_BUCKET,
    Prefix=ARTICLES_PREFIX
)

parquet_files = [
    obj['Key'] for obj in response.get('Contents', [])
    if obj['Key'].endswith('.parquet')
]
print(f"Found {len(parquet_files)} parquet files")

# download and combine
dfs = []
for key in parquet_files:
    local_path = os.path.join(tmp_dir, key.split("/")[-1])
    s3.download_file(PROC_BUCKET, key, local_path)
    df = pd.read_parquet(local_path)
    dfs.append(df)

articles_df = pd.concat(dfs, ignore_index=True)
print(f"Total articles loaded: {len(articles_df)}")

# drop rows with empty titles
articles_df = articles_df[
    articles_df['title'].notna() &
    (articles_df['title'] != '')
].copy()

# limit to 5000 articles to keep runtime reasonable
if len(articles_df) > 5000:
    articles_df = articles_df.head(5000)
    print("Trimmed to 5000 articles")

# ── generate embeddings ──────────────────────────────────
print("Generating embeddings (this takes 2-3 minutes)...")

texts = (
    articles_df['title'].fillna('') + ' ' +
    articles_df['abstract'].fillna('')
).tolist()

embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True
)
print(f"Embeddings shape: {embeddings.shape}")

# ── write to DynamoDB ────────────────────────────────────
print("Writing to DynamoDB...")
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table = dynamodb.Table(DYNAMO_TABLE)

success_count = 0
error_count = 0

with table.batch_writer() as batch:
    for idx, (_, row) in enumerate(articles_df.iterrows()):
        try:
            embedding_list = [
                Decimal(str(round(float(v), 6)))
                for v in embeddings[idx]
            ]

            item = {
                'article_id': str(row['article_id']),
                'title': str(row['title'])[:500],
                'abstract': str(row.get('abstract', ''))[:1000],
                'category': str(row.get('category', 'general')),
                'source': str(row.get('source', 'unknown')),
                'pub_date': str(row.get('pub_date', '')),
                'data_source': str(row.get('data_source', '')),
                'embedding': embedding_list,
                'embedding_dim': len(embedding_list),
                'text_used': texts[idx][:200]
            }

            batch.put_item(Item=item)
            success_count += 1

            if success_count % 100 == 0:
                print(f"Written {success_count} items...")

        except Exception as e:
            error_count += 1
            print(f"Error on row {idx}: {e}")
            continue

print(f"Done. Success: {success_count}, Errors: {error_count}")

# ── save embeddings backup to S3 ─────────────────────────
print("Saving embeddings backup to S3...")

embeddings_path = os.path.join(tmp_dir, 'article_embeddings.npy')
ids_path = os.path.join(tmp_dir, 'article_ids.csv')

np.save(embeddings_path, embeddings)
articles_df['article_id'].to_csv(ids_path, index=False)

s3.upload_file(
    embeddings_path,
    PROC_BUCKET,
    'embeddings/article_embeddings.npy'
)
s3.upload_file(
    ids_path,
    PROC_BUCKET,
    'embeddings/article_ids.csv'
)
print("Embeddings backup saved to S3.")
print("Phase 4 article embeddings complete.")