import pickle
import numpy as np
import pandas as pd
import boto3
import os
import tempfile
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

tmp_dir = tempfile.gettempdir()
s3 = boto3.client('s3', region_name='us-east-1')

# ── download MIND embeddings we saved in Phase 4 ─────────
print("Downloading MIND embeddings from S3...")
s3.download_file(
    'news-recommender-processed-st126687',
    'embeddings/mind_embeddings.npy',
    os.path.join(tmp_dir, 'mind_embeddings.npy')
)
s3.download_file(
    'news-recommender-processed-st126687',
    'embeddings/mind_article_ids.csv',
    os.path.join(tmp_dir, 'mind_article_ids.csv')
)

embeddings  = np.load(os.path.join(tmp_dir, 'mind_embeddings.npy'))
article_ids = pd.read_csv(
    os.path.join(tmp_dir, 'mind_article_ids.csv')
)['news_id'].tolist()

print(f"Embeddings shape : {embeddings.shape}")
print(f"Article IDs count: {len(article_ids)}")
print(f"Sample IDs       : {article_ids[:5]}")

# ── verify IDs are N format ───────────────────────────────
n_format = [a for a in article_ids if str(a).startswith('N')]
print(f"N-format IDs     : {len(n_format)} out of {len(article_ids)}")

# ── load popularity model for fallback ───────────────────
print("\nLoading popularity model...")
with open('model_popularity.pkl', 'rb') as f:
    pop_model = pickle.load(f)
popular_articles = pop_model['popular_articles']

# ── normalise embeddings ──────────────────────────────────
print("Normalising embeddings...")
normed_embeddings = normalize(embeddings)

# ── fit KNN ───────────────────────────────────────────────
print("Fitting KNN model...")
knn_model = NearestNeighbors(
    n_neighbors=20,
    metric='cosine',
    algorithm='brute',
    n_jobs=-1
)
knn_model.fit(normed_embeddings)

# ── build ID to index map ─────────────────────────────────
art_id_to_emb_idx = {
    str(aid): idx
    for idx, aid in enumerate(article_ids)
}

# ── verify N IDs are now in index ─────────────────────────
test_ids = ['N5940', 'N55689', 'N31958', 'N36779']
print("\nVerifying N-format IDs in new index:")
for aid in test_ids:
    exists = aid in art_id_to_emb_idx
    print(f"  {aid}: {exists}")

# ── save new KNN model ────────────────────────────────────
print("\nSaving new KNN model...")
new_knn_model = {
    'model':                knn_model,
    'embedding_article_ids': article_ids,
    'embeddings':           normed_embeddings,
    'art_id_to_emb_idx':    art_id_to_emb_idx,
    'popular_articles':     popular_articles,
}

with open('model_knn_fixed.pkl', 'wb') as f:
    pickle.dump(new_knn_model, f)
print("Saved model_knn_fixed.pkl")

# ── upload to S3 as latest model ─────────────────────────
print("Uploading to S3...")
s3.upload_file(
    'model_knn_fixed.pkl',
    'news-recommender-models-st126687',
    'registry/latest_model.pkl'
)
s3.upload_file(
    'model_knn_fixed.pkl',
    'news-recommender-models-st126687',
    'registry/all/knn_content_based.pkl'
)
print("Uploaded successfully.")
print("\nDone — KNN model now uses correct MIND N-format IDs.")