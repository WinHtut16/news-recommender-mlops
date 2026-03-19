import os
import json
import pickle
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from collections import defaultdict
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore')

# ── config ───────────────────────────────────────────────
MLFLOW_EXPERIMENT = 'news-recommender'
mlflow.set_experiment(MLFLOW_EXPERIMENT)

# ── load data ────────────────────────────────────────────
print("Loading training data...")
train_df = pd.read_parquet('train_interactions.parquet')
test_df  = pd.read_parquet('test_interactions.parquet')
articles_df = pd.read_parquet('local_articles.parquet')
embeddings = np.load('local_embeddings.npy')
article_ids_df = pd.read_csv('local_article_ids.csv')

with open('idx2article.json') as f:
    idx2article = json.load(f)

print(f"Train: {len(train_df)} | Test: {len(test_df)}")

# ── encode IDs to integers for sparse matrix ────────────
all_users    = pd.concat([train_df['user_id'],
                           test_df['user_id']]).unique()
all_articles = pd.concat([train_df['article_id'],
                           test_df['article_id']]).unique()

user2idx    = {u: i for i, u in enumerate(all_users)}
article2idx = {a: i for i, a in enumerate(all_articles)}
idx2art_map = {i: a for a, i in article2idx.items()}

train_df['u_idx'] = train_df['user_id'].map(user2idx)
train_df['a_idx'] = train_df['article_id'].map(article2idx)

n_users    = len(user2idx)
n_articles = len(article2idx)
print(f"Users: {n_users} | Articles: {n_articles}")

# ── build user-article sparse matrix ────────────────────
rows = train_df['u_idx'].values
cols = train_df['a_idx'].values
data = np.ones(len(train_df))
user_item_matrix = csr_matrix(
    (data, (rows, cols)),
    shape=(n_users, n_articles)
)

# ── evaluation helpers ───────────────────────────────────
def precision_at_k(recommended, relevant, k=5):
    hits = len(set(recommended[:k]) & set(relevant))
    return hits / k if k > 0 else 0

def recall_at_k(recommended, relevant, k=10):
    hits = len(set(recommended[:k]) & set(relevant))
    return hits / len(relevant) if len(relevant) > 0 else 0

def ndcg_at_k(recommended, relevant, k=10):
    dcg = sum(
        1 / np.log2(i + 2)
        for i, item in enumerate(recommended[:k])
        if item in relevant
    )
    ideal = min(len(relevant), k)
    idcg  = sum(1 / np.log2(i + 2) for i in range(ideal))
    return dcg / idcg if idcg > 0 else 0

def evaluate_recommendations(test_df, get_recs_fn, k=10):
    user_relevant = defaultdict(list)
    for _, row in test_df.iterrows():
        user_relevant[row['user_id']].append(row['article_id'])

    precisions, recalls, ndcgs = [], [], []
    for user_id, relevant in list(user_relevant.items())[:200]:
        try:
            recommended = get_recs_fn(user_id, k)
            precisions.append(precision_at_k(recommended, relevant, 5))
            recalls.append(recall_at_k(recommended, relevant, k))
            ndcgs.append(ndcg_at_k(recommended, relevant, k))
        except Exception:
            continue

    return {
        'precision_at_5': float(np.mean(precisions)) if precisions else 0.0,
        'recall_at_10':   float(np.mean(recalls))    if recalls    else 0.0,
        'ndcg_at_10':     float(np.mean(ndcgs))      if ndcgs      else 0.0,
    }

# ────────────────────────────────────────────────────────
# MODEL 1 — Popularity baseline
# ────────────────────────────────────────────────────────
print("\nTraining Model 1: Popularity Baseline...")

with mlflow.start_run(run_name='popularity-baseline'):
    mlflow.log_param('model_type', 'popularity_baseline')
    mlflow.log_param('train_size', len(train_df))

    article_popularity = (
        train_df.groupby('article_id')
        .size()
        .reset_index(name='click_count')
        .sort_values('click_count', ascending=False)
    )
    popular_articles = article_popularity['article_id'].tolist()

    def get_popularity_recs(user_id, k=10):
        clicked = set(
            train_df[train_df['user_id'] == user_id]['article_id']
        )
        return [a for a in popular_articles if a not in clicked][:k]

    metrics = evaluate_recommendations(test_df, get_popularity_recs)
    mlflow.log_metrics(metrics)

    with open('model_popularity.pkl', 'wb') as f:
        pickle.dump({'popular_articles': popular_articles}, f)
    mlflow.log_artifact('model_popularity.pkl')

    print("Popularity baseline metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

# ────────────────────────────────────────────────────────
# MODEL 2 — SVD Matrix Factorisation (sklearn TruncatedSVD)
# ────────────────────────────────────────────────────────
print("\nTraining Model 2: SVD Matrix Factorisation...")

with mlflow.start_run(run_name='svd-matrix-factorisation'):
    N_COMPONENTS = 50
    mlflow.log_params({
        'model_type':    'svd_matrix_factorisation',
        'n_components':  N_COMPONENTS,
        'train_size':    len(train_df),
    })

    svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=42)
    user_factors    = svd.fit_transform(user_item_matrix)   # (users, k)
    article_factors = svd.components_.T                     # (articles, k)

    # normalise for cosine similarity
    user_factors_norm    = normalize(user_factors)
    article_factors_norm = normalize(article_factors)

    def get_svd_recs(user_id, k=10):
        u_idx = user2idx.get(user_id)
        if u_idx is None:
            return popular_articles[:k]

        clicked = set(
            train_df[train_df['user_id'] == user_id]['article_id']
        )
        scores  = user_factors_norm[u_idx] @ article_factors_norm.T
        top_idx = np.argsort(scores)[::-1]

        recs = []
        for idx in top_idx:
            candidate = idx2art_map.get(idx)
            if candidate and candidate not in clicked:
                recs.append(candidate)
            if len(recs) >= k:
                break
        return recs

    metrics = evaluate_recommendations(test_df, get_svd_recs)
    mlflow.log_metrics(metrics)

    with open('model_svd.pkl', 'wb') as f:
        pickle.dump({
            'svd':                  svd,
            'user_factors_norm':    user_factors_norm,
            'article_factors_norm': article_factors_norm,
            'user2idx':             user2idx,
            'idx2art_map':          idx2art_map,
            'popular_articles':     popular_articles,
        }, f)
    mlflow.log_artifact('model_svd.pkl')

    print("SVD metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

# ────────────────────────────────────────────────────────
# MODEL 3 — KNN Content-Based Filtering
# ────────────────────────────────────────────────────────
print("\nTraining Model 3: KNN Content-Based...")

with mlflow.start_run(run_name='knn-content-based'):
    mlflow.log_params({
        'model_type':  'knn_content_based',
        'n_neighbors': 20,
        'metric':      'cosine',
        'train_size':  len(train_df),
    })

    embedding_article_ids = article_ids_df['article_id'].tolist()
    normed_embeddings     = normalize(embeddings)

    knn_model = NearestNeighbors(
        n_neighbors=20,
        metric='cosine',
        algorithm='brute',
        n_jobs=-1
    )
    knn_model.fit(normed_embeddings)

    art_id_to_emb_idx = {
        aid: idx for idx, aid in enumerate(embedding_article_ids)
    }

    def get_knn_recs(user_id, k=10):
        clicked = train_df[
            train_df['user_id'] == user_id
        ]['article_id'].tolist()

        if not clicked:
            return popular_articles[:k]

        seed     = clicked[-1]
        emb_idx  = art_id_to_emb_idx.get(seed)
        if emb_idx is None:
            return popular_articles[:k]

        seed_vec = normed_embeddings[emb_idx].reshape(1, -1)
        _, indices = knn_model.kneighbors(seed_vec)

        clicked_set = set(clicked)
        recs = []
        for idx in indices[0]:
            candidate = embedding_article_ids[idx]
            if candidate not in clicked_set:
                recs.append(candidate)
            if len(recs) >= k:
                break
        return recs

    metrics = evaluate_recommendations(test_df, get_knn_recs)
    mlflow.log_metrics(metrics)

    with open('model_knn.pkl', 'wb') as f:
        pickle.dump({
            'model':                knn_model,
            'embedding_article_ids': embedding_article_ids,
            'embeddings':           normed_embeddings,
            'art_id_to_emb_idx':    art_id_to_emb_idx,
            'popular_articles':     popular_articles,
        }, f)
    mlflow.log_artifact('model_knn.pkl')

    print("KNN metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

print("\nAll models trained successfully.")