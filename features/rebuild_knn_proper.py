import boto3
import pandas as pd
import numpy as np
import pickle
import os
import tempfile
from decimal import Decimal
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from boto3.dynamodb.conditions import Attr

# ── config ───────────────────────────────────────────────
PROC_BUCKET  = 'news-recommender-processed-st126687'
MODEL_BUCKET = 'news-recommender-models-st126687'

s3       = boto3.client('s3', region_name='us-east-1')
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table    = dynamodb.Table('article-embeddings')

tmp_dir     = tempfile.gettempdir()
project_tmp = os.path.join(tmp_dir, 'news_recommender')
os.makedirs(project_tmp, exist_ok=True)
print(f"Using temp dir: {project_tmp}")

# ── step 1: load MIND embeddings ──────────────────────────
print("\nStep 1: Loading MIND embeddings from S3...")
mind_emb_path = os.path.join(project_tmp, 'mind_embeddings.npy')
mind_ids_path = os.path.join(project_tmp, 'mind_article_ids.csv')

s3.download_file(PROC_BUCKET, 'embeddings/mind_embeddings.npy', mind_emb_path)
s3.download_file(PROC_BUCKET, 'embeddings/mind_article_ids.csv', mind_ids_path)

mind_embeddings  = np.load(mind_emb_path)
mind_article_ids = pd.read_csv(mind_ids_path)['news_id'].tolist()
print(f"MIND embeddings : {mind_embeddings.shape}")
print(f"MIND article IDs: {len(mind_article_ids)}")

# ── step 2: fetch all NewsAPI articles from DynamoDB ─────
print("\nStep 2: Fetching NewsAPI articles from DynamoDB...")
newsapi_items = []
scan_kwargs   = {
    'FilterExpression': 'data_source = :ds',
    'ExpressionAttributeValues': {':ds': 'newsapi'}
}

while True:
    response = table.scan(**scan_kwargs)
    newsapi_items.extend(response['Items'])
    if 'LastEvaluatedKey' not in response:
        break
    scan_kwargs['ExclusiveStartKey'] = response['LastEvaluatedKey']

print(f"NewsAPI articles in DynamoDB: {len(newsapi_items)}")

if len(newsapi_items) == 0:
    print("No NewsAPI articles found. Run write_newsapi_direct.py first.")
    exit()

# ── step 3: generate fresh embeddings for NewsAPI ────────
print("\nStep 3: Generating embeddings for NewsAPI articles...")
model = SentenceTransformer('all-MiniLM-L6-v2')

newsapi_ids   = [str(item['article_id']) for item in newsapi_items]
newsapi_texts = [
    f"{item.get('title', '')} {item.get('abstract', '')}".strip()
    for item in newsapi_items
]

newsapi_embeddings = model.encode(
    newsapi_texts,
    batch_size=64,
    show_progress_bar=True
)
print(f"NewsAPI embeddings: {newsapi_embeddings.shape}")

# ── step 4: save NewsAPI embeddings to S3 ────────────────
print("\nStep 4: Saving NewsAPI embeddings to S3...")
newsapi_emb_path = os.path.join(project_tmp, 'newsapi_embeddings.npy')
newsapi_ids_path = os.path.join(project_tmp, 'newsapi_article_ids.csv')

np.save(newsapi_emb_path, newsapi_embeddings)
pd.DataFrame({'article_id': newsapi_ids}).to_csv(
    newsapi_ids_path, index=False
)

s3.upload_file(newsapi_emb_path, PROC_BUCKET, 'embeddings/newsapi_embeddings.npy')
s3.upload_file(newsapi_ids_path, PROC_BUCKET, 'embeddings/newsapi_article_ids.csv')
print("NewsAPI embeddings saved to S3.")

# ── step 5: combine MIND + NewsAPI embeddings ────────────
print("\nStep 5: Combining MIND + NewsAPI embeddings...")
all_embeddings  = np.vstack([mind_embeddings, newsapi_embeddings])
all_article_ids = mind_article_ids + newsapi_ids

print(f"Combined index:")
print(f"  MIND articles   : {len(mind_article_ids)}")
print(f"  NewsAPI articles: {len(newsapi_ids)}")
print(f"  Total           : {len(all_article_ids)}")

# verify no duplicates
unique_ids = set(all_article_ids)
print(f"  Unique IDs      : {len(unique_ids)}")

# ── step 6: rebuild KNN on combined embeddings ───────────
print("\nStep 6: Rebuilding KNN model...")
normed_embeddings = normalize(all_embeddings)

knn_model = NearestNeighbors(
    n_neighbors=min(50, len(all_article_ids)),
    metric='cosine',
    algorithm='brute',
    n_jobs=-1
)
knn_model.fit(normed_embeddings)
print("KNN fitted on combined embeddings.")

# build article_id to embedding index map
art_id_to_emb_idx = {
    str(aid): idx
    for idx, aid in enumerate(all_article_ids)
}

# verify both MIND and NewsAPI IDs are in index
mind_sample    = mind_article_ids[:3]
newsapi_sample = newsapi_ids[:3]
print(f"\nVerifying index coverage:")
for aid in mind_sample:
    print(f"  MIND    {aid}: {'✓' if aid in art_id_to_emb_idx else '✗'}")
for aid in newsapi_sample:
    print(f"  NewsAPI {aid}: {'✓' if aid in art_id_to_emb_idx else '✗'}")

# ── step 7: load popularity model for fallback ────────────
print("\nStep 7: Loading popularity model...")
pop_path = 'model_popularity.pkl'
if not os.path.exists(pop_path):
    # try downloading from S3
    print("  Downloading from S3...")
    s3.download_file(
        MODEL_BUCKET,
        'registry/all/popularity_baseline.pkl',
        pop_path
    )

with open(pop_path, 'rb') as f:
    pop_model = pickle.load(f)
print(f"  Popular articles loaded: {len(pop_model['popular_articles'])}")

# ── step 8: save the properly combined model ─────────────
print("\nStep 8: Saving combined KNN model...")
combined_model = {
    'model':                 knn_model,
    'embedding_article_ids': all_article_ids,
    'embeddings':            normed_embeddings,
    'art_id_to_emb_idx':     art_id_to_emb_idx,
    'popular_articles':      pop_model['popular_articles'],
    'newsapi_article_ids':   newsapi_ids,   # track separately for boosting
    'mind_article_ids':      mind_article_ids,
}

model_path = 'model_knn_proper.pkl'
with open(model_path, 'wb') as f:
    pickle.dump(combined_model, f)
print(f"Saved {model_path} locally.")

# ── step 9: upload to S3 as latest model ─────────────────
print("\nStep 9: Uploading to S3...")
s3.upload_file(model_path, MODEL_BUCKET, 'registry/latest_model.pkl')
s3.upload_file(model_path, MODEL_BUCKET, 'registry/all/knn_proper.pkl')
print("Uploaded as latest_model.pkl")

# save combined embeddings backup
combined_emb_path = os.path.join(project_tmp, 'combined_embeddings.npy')
combined_ids_path = os.path.join(project_tmp, 'combined_article_ids.csv')
np.save(combined_emb_path, normed_embeddings)
pd.DataFrame({'article_id': all_article_ids}).to_csv(
    combined_ids_path, index=False
)
s3.upload_file(combined_emb_path, PROC_BUCKET, 'embeddings/combined_embeddings.npy')
s3.upload_file(combined_ids_path, PROC_BUCKET, 'embeddings/combined_article_ids.csv')
print("Combined embeddings backup saved to S3.")

# ── step 10: quick test ───────────────────────────────────
print("\nStep 10: Testing KNN with a NewsAPI seed...")
test_newsapi_id = newsapi_ids[0]
test_idx        = art_id_to_emb_idx[test_newsapi_id]
seed_vec        = normed_embeddings[test_idx].reshape(1, -1)
_, indices      = knn_model.kneighbors(seed_vec)

print(f"Seed article (NewsAPI): {test_newsapi_id}")
print(f"  Title: {newsapi_items[0].get('title', '')[:60]}")
print(f"Top 5 neighbors:")
for rank, idx in enumerate(indices[0][:5], 1):
    neighbor_id  = all_article_ids[idx]
    is_newsapi   = neighbor_id in set(newsapi_ids)
    source_label = 'NewsAPI' if is_newsapi else 'MIND'
    print(f"  {rank}. [{source_label}] {neighbor_id}")

newsapi_neighbors = sum(
    1 for idx in indices[0][:10]
    if all_article_ids[idx] in set(newsapi_ids)
)
print(f"\nNewsAPI articles in top 10 neighbors: {newsapi_neighbors}/10")
print("\n✓ rebuild_knn_proper.py complete!")
print("→ Update Lambda MODEL_VERSION env variable to force fresh model load.")