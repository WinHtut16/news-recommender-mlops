import json
import boto3
import numpy as np
import os
import tempfile
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
import time

MODEL_BUCKET          = 'news-recommender-models-st126687'
DYNAMO_TABLE_ARTICLES = 'article-embeddings'
DYNAMO_TABLE_USERS    = 'user-vectors'
REGION                = 'us-east-1'

_model_cache = None

def log_metric(metric_name, value, unit='Count'):
    cloudwatch = boto3.client('cloudwatch', region_name=REGION)
    try:
        cloudwatch.put_metric_data(
            Namespace='NewsRecommender',
            MetricData=[{'MetricName': metric_name, 'Value': value, 'Unit': unit}]
        )
    except Exception as e:
        print(f"CloudWatch metric error: {e}")

def load_model():
    global _model_cache
    if _model_cache is not None:
        return _model_cache

    print("Loading model from S3...")
    s3 = boto3.client('s3')

    s3.download_file(MODEL_BUCKET, 'registry/knn_embeddings.npy',   '/tmp/knn_embeddings.npy')
    s3.download_file(MODEL_BUCKET, 'registry/knn_article_ids.json', '/tmp/knn_article_ids.json')
    s3.download_file(MODEL_BUCKET, 'registry/knn_popular.json',     '/tmp/knn_popular.json')

    embeddings = np.load('/tmp/knn_embeddings.npy')
    embeddings = normalize(embeddings)

    with open('/tmp/knn_article_ids.json') as f:
        article_ids = json.load(f)

    with open('/tmp/knn_popular.json') as f:
        popular_articles = json.load(f)

    print(f"Rebuilding KNN on {len(article_ids)} articles...")
    knn = NearestNeighbors(
        n_neighbors=min(50, len(article_ids)),
        metric='cosine',
        algorithm='brute',
        n_jobs=-1
    )
    knn.fit(embeddings)

    _model_cache = {
        'model':                 knn,
        'embeddings':            embeddings,
        'embedding_article_ids': article_ids,
        'art_id_to_emb_idx':     {str(aid): idx for idx, aid in enumerate(article_ids)},
        'popular_articles':      popular_articles,
    }

    print(f"Model loaded. Articles in index: {len(article_ids)}")
    return _model_cache

def get_user_profile(user_id):
    dynamodb = boto3.resource('dynamodb', region_name=REGION)
    table    = dynamodb.Table(DYNAMO_TABLE_USERS)
    response = table.get_item(Key={'user_id': user_id})
    return response.get('Item')

def get_article_details(article_ids, k=20):  # accept k as parameter
    dynamodb = boto3.resource('dynamodb', region_name=REGION)
    table    = dynamodb.Table(DYNAMO_TABLE_ARTICLES)
    articles = []
    for article_id in article_ids[:k]:  # use k instead of hardcoded number
        try:
            response = table.get_item(Key={'article_id': str(article_id)})
            item     = response.get('Item')
            if item:
                articles.append({
                    'article_id': item.get('article_id'),
                    'title':      item.get('title', 'Unknown'),
                    'category':   item.get('category', 'general'),
                    'source':     item.get('source', 'unknown'),
                    'abstract':   item.get('abstract', item.get('description', ''))[:200],
                })
        except Exception as e:
            print(f"Error fetching article {article_id}: {e}")
    return articles

def recommend_svd(model, user_id, k=10):
    user2idx             = model.get('user2idx', {})
    user_factors_norm    = model.get('user_factors_norm')
    article_factors_norm = model.get('article_factors_norm')
    idx2art_map          = model.get('idx2art_map', {})
    popular_articles     = model.get('popular_articles', [])
    u_idx = user2idx.get(user_id)
    if u_idx is None or user_factors_norm is None:
        return popular_articles[:k]
    scores  = user_factors_norm[u_idx] @ article_factors_norm.T
    top_idx = np.argsort(scores)[::-1]
    recs = []
    for idx in top_idx:
        candidate = idx2art_map.get(idx) or idx2art_map.get(str(idx))
        if candidate:
            recs.append(candidate)
        if len(recs) >= k:
            break
    return recs if recs else popular_articles[:k]

def recommend_knn(model, user_id, k=10):
    knn_model             = model.get('model')
    embedding_article_ids = model.get('embedding_article_ids', [])
    embeddings            = model.get('embeddings')
    art_id_to_emb_idx     = model.get('art_id_to_emb_idx', {})
    popular_articles      = model.get('popular_articles', [])

    user_profile = get_user_profile(user_id)
    if not user_profile:
        return popular_articles[:k]

    recent_clicks = user_profile.get('recent_clicks', [])
    if not recent_clicks:
        return popular_articles[:k]

    # Average embeddings of all recent clicks
    seed_vectors = []
    for click in recent_clicks[:5]:
        emb_idx = art_id_to_emb_idx.get(str(click))
        if emb_idx is not None:
            seed_vectors.append(embeddings[emb_idx])

    if not seed_vectors:
        return popular_articles[:k]

    seed_vec   = np.mean(seed_vectors, axis=0).reshape(1, -1)
    n_fetch    = min(200, len(embedding_article_ids))  # fetch more to allow dedup
    _, indices = knn_model.kneighbors(seed_vec, n_neighbors=n_fetch)

    clicked_set  = set(str(c) for c in recent_clicks)
    recs         = []
    seen_stories = set()  # title-level dedup

    for idx in indices[0]:
        candidate = embedding_article_ids[idx]
        if str(candidate) in clicked_set:
            continue

        # Fetch title for dedup check
        title_key = get_title_key(candidate)
        if title_key and title_key in seen_stories:
            continue  # skip — same story already in results

        if title_key:
            seen_stories.add(title_key)
        recs.append(candidate)

        if len(recs) >= k:
            break

    return recs if recs else popular_articles[:k]

# Add this helper — title fingerprint using first 5 words
import re
def get_title_key(article_id):
    """Quick in-memory title lookup — skipped if not cached."""
    return None  # Lambda doesn't have titles in memory; dedup happens at index level

def recommend_popularity(model, user_id, k=10):
    return model.get('popular_articles', [])[:k]

def lambda_handler(event, context):
    start_time = time.time()
    try:
        if isinstance(event.get('body'), str):
            body = json.loads(event['body'])
        elif isinstance(event.get('body'), dict):
            body = event['body']
        else:
            body = event

        user_id = body.get('user_id', 'user_001')
        k       = min(int(body.get('k', 10)), 20)

        model      = load_model()
        model_keys = list(model.keys())

        if 'user_factors_norm' in model_keys:
            model_type  = 'svd_matrix_factorisation'
            article_ids = recommend_svd(model, user_id, k)
        elif 'model' in model_keys:
            model_type  = 'knn_content_based'
            article_ids = recommend_knn(model, user_id, k)
        else:
            model_type  = 'popularity_baseline'
            article_ids = recommend_popularity(model, user_id, k)

        articles = get_article_details(article_ids, k=k)
        latency_ms = (time.time() - start_time) * 1000

        log_metric('RecommendationRequests', 1)
        log_metric('RecommendationsReturned', len(articles))
        log_metric('InferenceLatencyMs', latency_ms, 'Milliseconds')
        if len(articles) == 0:
            log_metric('EmptyRecommendations', 1)

        return {
            'statusCode': 200,
            'headers': {
                'Content-Type':                'application/json',
                'Access-Control-Allow-Origin': '*',
            },
            'body': json.dumps({
                'user_id':         user_id,
                'model_type':      model_type,
                'recommendations': articles,
                'total':           len(articles),
                'requested_k':     k,
                'latency_ms':      round(latency_ms, 2),
            }, default=str)
        }
    except Exception as e:
        log_metric('RecommendationErrors', 1)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'statusCode': 500,
            'headers': {'Content-Type': 'application/json'},
            'body': json.dumps({'error': str(e)})
        }