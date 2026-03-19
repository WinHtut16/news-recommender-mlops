import os
import tempfile
import boto3
import pandas as pd
import numpy as np

# ── config ───────────────────────────────────────────────
PROC_BUCKET = 'news-recommender-processed-st126687'
RAW_BUCKET = 'news-recommender-raw-st126687'
tmp_dir = tempfile.gettempdir()
s3 = boto3.client('s3', region_name='us-east-1')

def download_parquet_folder(bucket, prefix, label):
    response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
    files = [
        obj['Key'] for obj in response.get('Contents', [])
        if obj['Key'].endswith('.parquet')
    ]
    if not files:
        print(f"No parquet files found at {prefix}")
        return pd.DataFrame()
    dfs = []
    for key in files:
        local_path = os.path.join(tmp_dir, key.split('/')[-1])
        s3.download_file(bucket, key, local_path)
        dfs.append(pd.read_parquet(local_path))
    df = pd.concat(dfs, ignore_index=True)
    print(f"{label}: {len(df)} rows loaded")
    return df

# download all processed data
articles_df = download_parquet_folder(
    PROC_BUCKET, 'articles/', 'Articles'
)
behaviors_df = download_parquet_folder(
    PROC_BUCKET, 'users/behaviors/', 'Behaviors'
)
user_vectors_df = download_parquet_folder(
    PROC_BUCKET, 'users/vectors/', 'User vectors'
)
logs_df = download_parquet_folder(
    PROC_BUCKET, 'users/logs/', 'User logs'
)

# download embeddings numpy array
print("Downloading embeddings...")
embeddings_path = os.path.join(tmp_dir, 'article_embeddings.npy')
ids_path = os.path.join(tmp_dir, 'article_ids.csv')
s3.download_file(
    PROC_BUCKET, 'embeddings/article_embeddings.npy', embeddings_path
)
s3.download_file(
    PROC_BUCKET, 'embeddings/article_ids.csv', ids_path
)
embeddings = np.load(embeddings_path)
article_ids = pd.read_csv(ids_path)
print(f"Embeddings loaded: {embeddings.shape}")

# save locally for training scripts to use
articles_df.to_parquet('local_articles.parquet', index=False)
behaviors_df.to_parquet('local_behaviors.parquet', index=False)
user_vectors_df.to_parquet('local_user_vectors.parquet', index=False)
logs_df.to_parquet('local_logs.parquet', index=False)
np.save('local_embeddings.npy', embeddings)
article_ids.to_csv('local_article_ids.csv', index=False)

print("\nAll data saved locally. Ready for training.")
print(f"Articles : {len(articles_df)}")
print(f"Behaviors: {len(behaviors_df)}")
print(f"Users    : {len(user_vectors_df)}")
print(f"Logs     : {len(logs_df)}")