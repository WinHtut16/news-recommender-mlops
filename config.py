# ── Shared configuration for News Recommender project ────
# Update these values if you change bucket names or API endpoint

# AWS
REGION       = 'us-east-1'
RAW_BUCKET   = 'news-recommender-raw-st126687'
PROC_BUCKET  = 'news-recommender-processed-st126687'
MODEL_BUCKET = 'news-recommender-models-st126687'

# DynamoDB
DYNAMO_ARTICLES = 'article-embeddings'
DYNAMO_USERS    = 'user-vectors'

# API Gateway
API_BASE_URL = 'https://17c5cqyr6h.execute-api.us-east-1.amazonaws.com'
REC_URL      = f'{API_BASE_URL}/recommend'
CLICK_URL    = f'{API_BASE_URL}/click'

# NewsAPI — replace with your own key
NEWSAPI_KEY  = 'YOUR_NEWSAPI_KEY'

# Model
MODEL_KEY    = 'registry/latest_model.pkl'
