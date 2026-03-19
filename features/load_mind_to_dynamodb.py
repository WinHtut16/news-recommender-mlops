import boto3
import pandas as pd
import numpy as np
from decimal import Decimal
from sentence_transformers import SentenceTransformer
import os
import tempfile
import pickle

# ── config ───────────────────────────────────────────────
RAW_BUCKET   = 'news-recommender-raw-st126687'
PROC_BUCKET  = 'news-recommender-processed-st126687'
DYNAMO_TABLE = 'article-embeddings'
tmp_dir      = tempfile.gettempdir()

s3       = boto3.client('s3', region_name='us-east-1')
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table    = dynamodb.Table(DYNAMO_TABLE)

# ── load popularity model to get popular article IDs ─────
print("Loading popularity model...")
with open('model_popularity.pkl', 'rb') as f:
    pop_model = pickle.load(f)

popular_articles = pop_model['popular_articles']
print(f"Total popular articles: {len(popular_articles)}")
print(f"Sample: {popular_articles[:5]}")

# ── load ALL MIND news TSV files from S3 ─────────────────
print("\nLoading all MIND news files from S3...")

response = s3.list_objects_v2(
    Bucket=RAW_BUCKET,
    Prefix='mind/news/'
)

dfs = []
for obj in response.get('Contents', []):
    key = obj['Key']
    if key.endswith('.tsv'):
        local_path = os.path.join(tmp_dir, key.split('/')[-1])
        s3.download_file(RAW_BUCKET, key, local_path)
        df = pd.read_csv(
            local_path,
            sep='\t',
            header=None,
            names=[
                'news_id', 'category', 'subcategory',
                'title', 'abstract', 'url',
                'title_entities', 'abstract_entities'
            ]
        )
        dfs.append(df)
        print(f"  Loaded {len(df)} articles from {key}")

mind_df = pd.concat(dfs, ignore_index=True)
mind_df = mind_df.drop_duplicates(subset=['news_id'])
print(f"Total unique MIND articles: {len(mind_df)}")

# ── sort by popularity — put popular articles first ───────
print("\nSorting by popularity...")
popular_set = set(popular_articles)
mind_df['is_popular'] = mind_df['news_id'].isin(popular_set).astype(int)
mind_df['popularity_rank'] = mind_df['news_id'].apply(
    lambda x: popular_articles.index(x)
    if x in popular_set else 99999
)
mind_df = mind_df.sort_values('popularity_rank').reset_index(drop=True)

print(f"Popular articles in MIND: {mind_df['is_popular'].sum()}")
print(f"Sample sorted IDs: {mind_df['news_id'].head(5).tolist()}")

# ── clean up ─────────────────────────────────────────────
mind_df['title']       = mind_df['title'].fillna('').astype(str)
mind_df['abstract']    = mind_df['abstract'].fillna('').astype(str)
mind_df['category']    = mind_df['category'].fillna('general').astype(str)
mind_df['subcategory'] = mind_df['subcategory'].fillna('').astype(str)
mind_df = mind_df[mind_df['title'].str.len() > 3].copy()

# take top 10000 — now these are the MOST POPULAR articles
mind_df = mind_df.head(10000).copy()
print(f"Articles to load: {len(mind_df)}")

# verify overlap before loading
overlap_before = set(mind_df['news_id'].tolist()) & popular_set
print(f"Overlap with popular articles: {len(overlap_before)}")

# ── generate embeddings ───────────────────────────────────
print("\nLoading sentence-transformers model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

texts = (
    mind_df['title'].fillna('') + ' ' +
    mind_df['abstract'].fillna('')
).tolist()

print(f"Generating embeddings for {len(texts)} articles...")
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True
)
print(f"Embeddings shape: {embeddings.shape}")

# ── write to DynamoDB ─────────────────────────────────────
print("\nWriting to DynamoDB...")

success_count = 0
error_count   = 0

with table.batch_writer() as batch:
    for idx, (_, row) in enumerate(mind_df.iterrows()):
        try:
            embedding_list = [
                Decimal(str(round(float(v), 6)))
                for v in embeddings[idx]
            ]

            item = {
                'article_id':    str(row['news_id']),
                'title':         str(row['title'])[:500],
                'abstract':      str(row['abstract'])[:1000],
                'category':      str(row['category']).lower(),
                'subcategory':   str(row['subcategory']).lower(),
                'source':        'microsoft_mind',
                'pub_date':      '',
                'data_source':   'mind',
                'embedding':     embedding_list,
                'embedding_dim': len(embedding_list),
                'text_used':     texts[idx][:200],
                'is_popular':    int(row['is_popular']),
            }

            batch.put_item(Item=item)
            success_count += 1

            if success_count % 500 == 0:
                print(f"  Written {success_count} items...")

        except Exception as e:
            error_count += 1
            print(f"Error on row {idx}: {e}")
            continue

print(f"\nDone. Success: {success_count}, Errors: {error_count}")

# ── save updated embeddings to S3 ─────────────────────────
print("\nSaving updated embeddings to S3...")
np.save(os.path.join(tmp_dir, 'mind_embeddings.npy'), embeddings)
mind_df['news_id'].to_csv(
    os.path.join(tmp_dir, 'mind_article_ids.csv'),
    index=False
)
s3.upload_file(
    os.path.join(tmp_dir, 'mind_embeddings.npy'),
    PROC_BUCKET,
    'embeddings/mind_embeddings.npy'
)
s3.upload_file(
    os.path.join(tmp_dir, 'mind_article_ids.csv'),
    PROC_BUCKET,
    'embeddings/mind_article_ids.csv'
)
print("Backup saved to S3.")

# ── final overlap verification ────────────────────────────
print("\n=== Final verification ===")
popular_100 = set(popular_articles[:100])
loaded_ids  = set(mind_df['news_id'].tolist())
overlap_100 = popular_100 & loaded_ids
overlap_all = popular_set & loaded_ids

print(f"Top 100 popular articles covered : {len(overlap_100)}/100")
print(f"All popular articles covered     : {len(overlap_all)}/{len(popular_set)}")
print(f"Sample overlapping IDs           : {list(overlap_100)[:5]}")

if len(overlap_100) >= 80:
    print("\nExcellent! DynamoDB is ready for Lambda serving.")
elif len(overlap_100) >= 50:
    print("\nGood enough for demo purposes.")
else:
    print("\nStill low overlap — check if MIND files loaded correctly.")