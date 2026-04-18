# features/deduplicate_and_rebuild.py
import tempfile
import os

TMP_DIR = tempfile.gettempdir()
print(f"Using temp dir: {TMP_DIR}")

import boto3
import numpy as np
import json
import re
import pickle
import pandas as pd
from boto3.dynamodb.conditions import Attr
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer

PROC_BUCKET  = 'news-recommender-processed-st126687'
MODEL_BUCKET = 'news-recommender-models-st126687'

s3       = boto3.client('s3', region_name='us-east-1')
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table    = dynamodb.Table('article-embeddings')

# ── Step 1: Fetch all NewsAPI articles ───────────────────
print("\nStep 1: Fetching NewsAPI articles from DynamoDB...")
items = []
scan_kwargs = {'FilterExpression': Attr('source').eq('newsapi')}
page = 0

while True:
    response = table.scan(**scan_kwargs)
    batch = response.get('Items', [])
    items.extend(batch)
    page += 1
    print(f"  Page {page} | +{len(batch)} | Total: {len(items)}", end='\r')
    if 'LastEvaluatedKey' not in response:
        break
    scan_kwargs['ExclusiveStartKey'] = response['LastEvaluatedKey']

print(f"\nTotal NewsAPI articles fetched: {len(items)}")

# ── Step 2: Deduplicate by title fingerprint ─────────────
print("\nStep 2: Deduplicating...")

def story_key(title):
    words = re.sub(r'[^a-zA-Z\s]', '', title.lower()).split()
    return ' '.join(sorted(words[:6]))

seen_keys = {}
for i, item in enumerate(items, 1):
    title = item.get('title', '')
    if not title:
        continue
    key = story_key(title)
    if key not in seen_keys:
        seen_keys[key] = item
    else:
        # Keep the one with the better description
        if len(item.get('description', '')) > len(seen_keys[key].get('description', '')):
            seen_keys[key] = item
    if i % 5000 == 0:
        print(f"  Processed {i}/{len(items)} | Unique so far: {len(seen_keys)}")

unique_items = list(seen_keys.values())
print(f"Unique articles after dedup: {len(unique_items)}  (removed {len(items) - len(unique_items)} duplicates)")

if not unique_items:
    raise ValueError("No NewsAPI articles after dedup — check DynamoDB source field.")

# ── Step 3: Load MIND embeddings ─────────────────────────
print("\nStep 3: Loading MIND embeddings from S3...")
mind_emb_path = os.path.join(TMP_DIR, 'mind_embeddings.npy')
mind_ids_path = os.path.join(TMP_DIR, 'mind_ids.csv')

s3.download_file(PROC_BUCKET, 'embeddings/mind_embeddings.npy',  mind_emb_path)
s3.download_file(PROC_BUCKET, 'embeddings/mind_article_ids.csv', mind_ids_path)

mind_embeddings  = np.load(mind_emb_path)
mind_article_ids = pd.read_csv(mind_ids_path)['news_id'].tolist()
print(f"  MIND: {len(mind_article_ids)} articles, shape {mind_embeddings.shape}")

# ── Step 4: Generate embeddings for deduplicated NewsAPI ─
print("\nStep 4: Generating embeddings for deduplicated NewsAPI articles...")
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

newsapi_ids   = [str(item['article_id']) for item in unique_items]
newsapi_texts = [
    f"{item.get('title', '')} {item.get('description', '')}".strip()
    for item in unique_items
]

newsapi_embeddings = embed_model.encode(
    newsapi_texts,
    batch_size=64,
    show_progress_bar=True
)
print(f"  NewsAPI embeddings shape: {newsapi_embeddings.shape}")

# ── Step 5: Combine MIND + NewsAPI ───────────────────────
print("\nStep 5: Combining embeddings...")
all_embeddings  = np.vstack([mind_embeddings, newsapi_embeddings])
all_article_ids = mind_article_ids + newsapi_ids

print(f"  MIND:    {len(mind_article_ids)}")
print(f"  NewsAPI: {len(newsapi_ids)}")
print(f"  Total:   {len(all_article_ids)}")

normed = normalize(all_embeddings)
print("  Normalization complete.")

# ── Step 6: Rebuild KNN ──────────────────────────────────
print("\nStep 6: Fitting KNN...")
knn = NearestNeighbors(
    n_neighbors=min(50, len(all_article_ids)),
    metric='cosine',
    algorithm='brute',
    n_jobs=-1
)
knn.fit(normed)
print("  KNN fitted.")

# ── Step 7: Load popularity model ────────────────────────
print("\nStep 7: Loading popularity model...")
pop_path = os.path.join(TMP_DIR, 'pop.pkl')
try:
    s3.download_file(MODEL_BUCKET, 'registry/all/popularity_baseline.pkl', pop_path)
    with open(pop_path, 'rb') as f:
        pop_model = pickle.load(f)
    popular_articles = pop_model['popular_articles']
    print(f"  Loaded {len(popular_articles)} popular articles")
except Exception as e:
    print(f"  ⚠️  Could not load popularity model: {e}")
    print("  Using top NewsAPI IDs as fallback")
    popular_articles = newsapi_ids[:100]

# ── Step 8: Upload to S3 ─────────────────────────────────
print("\nStep 8: Saving and uploading to S3...")

emb_path = os.path.join(TMP_DIR, 'knn_embeddings.npy')
ids_path = os.path.join(TMP_DIR, 'knn_article_ids.json')
pop_out  = os.path.join(TMP_DIR, 'knn_popular.json')

np.save(emb_path, normed)
with open(ids_path, 'w') as f:
    json.dump(all_article_ids, f)
with open(pop_out, 'w') as f:
    json.dump(popular_articles, f)

s3.upload_file(emb_path, MODEL_BUCKET, 'registry/knn_embeddings.npy')
s3.upload_file(ids_path, MODEL_BUCKET, 'registry/knn_article_ids.json')
s3.upload_file(pop_out,  MODEL_BUCKET, 'registry/knn_popular.json')

print(f"\n✅ Done.")
print(f"   Unique articles in index: {len(all_article_ids)}")
print(f"   (MIND: {len(mind_article_ids)} + NewsAPI deduplicated: {len(newsapi_ids)})")
print(f"\n→ Now update Lambda env var to force cold start.")