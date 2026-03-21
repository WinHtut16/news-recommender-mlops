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

# ── config ───────────────────────────────────────────────
RAW_BUCKET   = 'news-recommender-raw-st126687'
PROC_BUCKET  = 'news-recommender-processed-st126687'
MODEL_BUCKET = 'news-recommender-models-st126687'

s3       = boto3.client('s3', region_name='us-east-1')
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table    = dynamodb.Table('article-embeddings')

# use project subdirectory in temp to avoid Windows permission issues
tmp_dir     = tempfile.gettempdir()
project_tmp = os.path.join(tmp_dir, 'news_recommender')
os.makedirs(project_tmp, exist_ok=True)
print(f"Using temp dir: {project_tmp}")

# ── load existing MIND embeddings from S3 ────────────────
print("Loading existing MIND embeddings from S3...")
mind_emb_path = os.path.join(project_tmp, 'mind_embeddings.npy')
mind_ids_path = os.path.join(project_tmp, 'mind_article_ids.csv')

s3.download_file(PROC_BUCKET, 'embeddings/mind_embeddings.npy', mind_emb_path)
s3.download_file(PROC_BUCKET, 'embeddings/mind_article_ids.csv', mind_ids_path)

mind_embeddings  = np.load(mind_emb_path)
mind_article_ids = pd.read_csv(mind_ids_path)['news_id'].tolist()
print(f"MIND embeddings shape : {mind_embeddings.shape}")
print(f"MIND article IDs count: {len(mind_article_ids)}")

# ── load NewsAPI articles from S3 processed ───────────────
print("\nLoading NewsAPI articles from S3 processed bucket...")
response      = s3.list_objects_v2(Bucket=PROC_BUCKET, Prefix='articles/')
parquet_files = [
    obj['Key'] for obj in response.get('Contents', [])
    if obj['Key'].endswith('.parquet')
]
print(f"Found {len(parquet_files)} parquet files")

dfs = []
for key in parquet_files:
    local_path = os.path.join(project_tmp, key.split('/')[-1])
    s3.download_file(PROC_BUCKET, key, local_path)
    dfs.append(pd.read_parquet(local_path))

articles_df = pd.concat(dfs, ignore_index=True)
print(f"Total articles in processed bucket: {len(articles_df)}")
print(f"Data sources: {articles_df['data_source'].value_counts().to_dict()}")

# keep only NewsAPI articles
newsapi_df = articles_df[
    articles_df['data_source'] == 'newsapi'
].copy()
newsapi_df = newsapi_df[
    newsapi_df['title'].str.len() > 5
].drop_duplicates(subset=['article_id'])

print(f"NewsAPI articles found: {len(newsapi_df)}")

if len(newsapi_df) == 0:
    print("\nNo NewsAPI articles found in processed bucket.")
    print("This means the Glue ETL job hasn't run yet with NewsAPI data.")
    print("Either:")
    print("  1. Trigger the Glue ETL job manually in AWS console")
    print("  2. Or wait for EventBridge to collect more NewsAPI articles first")
    print("\nSkipping NewsAPI embedding step — rebuilding KNN with MIND only.")

    # still rebuild KNN cleanly from existing MIND data
    normed = normalize(mind_embeddings)
    knn    = NearestNeighbors(n_neighbors=20, metric='cosine', algorithm='brute', n_jobs=-1)
    knn.fit(normed)
    art_id_to_emb_idx = {str(aid): idx for idx, aid in enumerate(mind_article_ids)}

    with open('model_popularity.pkl', 'rb') as f:
        pop_model = pickle.load(f)

    model = {
        'model':                knn,
        'embedding_article_ids': mind_article_ids,
        'embeddings':           normed,
        'art_id_to_emb_idx':    art_id_to_emb_idx,
        'popular_articles':     pop_model['popular_articles'],
    }
    with open('model_knn_combined.pkl', 'wb') as f:
        pickle.dump(model, f)
    s3.upload_file('model_knn_combined.pkl', MODEL_BUCKET, 'registry/latest_model.pkl')
    print("Rebuilt clean MIND-only KNN and uploaded to S3.")
    exit()

# limit to 2000 most recent NewsAPI articles
newsapi_df = newsapi_df.head(2000).copy()
print(f"Using {len(newsapi_df)} NewsAPI articles")

# ── generate embeddings for NewsAPI articles ──────────────
print("\nGenerating embeddings for NewsAPI articles...")
st_model = SentenceTransformer('all-MiniLM-L6-v2')
texts    = (
    newsapi_df['title'].fillna('') + ' ' +
    newsapi_df['abstract'].fillna('')
).tolist()

newsapi_embeddings = st_model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True
)
print(f"NewsAPI embeddings shape: {newsapi_embeddings.shape}")

# ── write NewsAPI articles to DynamoDB ────────────────────
print("\nWriting NewsAPI articles to DynamoDB...")
success = 0
errors  = 0

with table.batch_writer() as batch:
    for idx, (_, row) in enumerate(newsapi_df.iterrows()):
        try:
            embedding_list = [
                Decimal(str(round(float(v), 6)))
                for v in newsapi_embeddings[idx]
            ]
            batch.put_item(Item={
                'article_id':    str(row['article_id']),
                'title':         str(row['title'])[:500],
                'abstract':      str(row.get('abstract', ''))[:1000],
                'category':      str(row.get('category', 'general')).lower(),
                'source':        str(row.get('source', 'newsapi')),
                'pub_date':      str(row.get('pub_date', '')),
                'data_source':   'newsapi',
                'embedding':     embedding_list,
                'embedding_dim': len(embedding_list),
                'text_used':     texts[idx][:200],
                'is_popular':    0,
            })
            success += 1
            if success % 200 == 0:
                print(f"  Written {success} NewsAPI articles...")
        except Exception as e:
            errors += 1
            print(f"Error on row {idx}: {e}")

print(f"Written {success} NewsAPI articles to DynamoDB. Errors: {errors}")

# ── rebuild KNN with MIND + NewsAPI combined ──────────────
print("\nRebuilding KNN model with MIND + NewsAPI combined...")

newsapi_ids    = newsapi_df['article_id'].tolist()
all_embeddings = np.vstack([mind_embeddings, newsapi_embeddings])
all_ids        = mind_article_ids + newsapi_ids

print(f"Combined index:")
print(f"  MIND articles   : {len(mind_article_ids)}")
print(f"  NewsAPI articles: {len(newsapi_ids)}")
print(f"  Total           : {len(all_ids)}")

normed_embeddings = normalize(all_embeddings)

knn_model = NearestNeighbors(
    n_neighbors=20,
    metric='cosine',
    algorithm='brute',
    n_jobs=-1
)
knn_model.fit(normed_embeddings)
print("KNN fitted.")

art_id_to_emb_idx = {
    str(aid): idx for idx, aid in enumerate(all_ids)
}

# load popularity model for fallback
with open('model_popularity.pkl', 'rb') as f:
    pop_model = pickle.load(f)

# save combined model
new_model = {
    'model':                 knn_model,
    'embedding_article_ids': all_ids,
    'embeddings':            normed_embeddings,
    'art_id_to_emb_idx':     art_id_to_emb_idx,
    'popular_articles':      pop_model['popular_articles'],
}

with open('model_knn_combined.pkl', 'wb') as f:
    pickle.dump(new_model, f)
print("Saved model_knn_combined.pkl locally.")

# upload to S3 as latest
s3.upload_file('model_knn_combined.pkl', MODEL_BUCKET, 'registry/latest_model.pkl')
s3.upload_file('model_knn_combined.pkl', MODEL_BUCKET, 'registry/all/knn_combined.pkl')
print("Uploaded combined KNN model to S3 as latest_model.pkl.")

# save updated embeddings backup
np.save(os.path.join(project_tmp, 'combined_embeddings.npy'), normed_embeddings)
pd.DataFrame({'article_id': all_ids}).to_csv(
    os.path.join(project_tmp, 'combined_article_ids.csv'), index=False
)
s3.upload_file(
    os.path.join(project_tmp, 'combined_embeddings.npy'),
    PROC_BUCKET, 'embeddings/combined_embeddings.npy'
)
s3.upload_file(
    os.path.join(project_tmp, 'combined_article_ids.csv'),
    PROC_BUCKET, 'embeddings/combined_article_ids.csv'
)
print("Saved combined embeddings backup to S3.")

# ── final verification ────────────────────────────────────
newsapi_in_index = sum(1 for aid in newsapi_ids if aid in art_id_to_emb_idx)
mind_in_index    = sum(1 for aid in mind_article_ids if aid in art_id_to_emb_idx)

print(f"\nFinal verification:")
print(f"  MIND articles in index   : {mind_in_index}/{len(mind_article_ids)}")
print(f"  NewsAPI articles in index: {newsapi_in_index}/{len(newsapi_ids)}")
print(f"  Total articles in index  : {len(art_id_to_emb_idx)}")
print("\nfix_newsapi_gap.py complete!")
print("Next: update Lambda MODEL_VERSION env variable to force fresh model load.")