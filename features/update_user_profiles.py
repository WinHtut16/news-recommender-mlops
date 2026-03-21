import json
import boto3
from decimal import Decimal
from collections import defaultdict

# ── config ───────────────────────────────────────────────
RAW_BUCKET = 'news-recommender-raw-st126687'

s3       = boto3.client('s3', region_name='us-east-1')
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
table    = dynamodb.Table('user-vectors')

# ── load new simulated logs from S3 ──────────────────────
print("Loading new simulated logs from S3...")
resp = s3.get_object(
    Bucket=RAW_BUCKET,
    Key='user-logs/simulated_user_logs_v2.json'
)
logs = json.loads(resp['Body'].read())
print(f"Loaded {len(logs)} interactions")

# ── filter clicks only ────────────────────────────────────
clicks = [l for l in logs if l['action'] == 'click']
print(f"Click interactions: {len(clicks)}")

# ── group by user ─────────────────────────────────────────
user_clicks     = defaultdict(list)
user_categories = defaultdict(lambda: defaultdict(int))

for click in clicks:
    user_id    = click['user_id']
    article_id = click['article_id']
    category   = click['category']
    user_clicks[user_id].append(article_id)
    user_categories[user_id][category] += 1

print(f"Unique users with clicks: {len(user_clicks)}")

# ── update DynamoDB user profiles ────────────────────────
print("Updating DynamoDB user profiles...")
success = 0
errors  = 0

with table.batch_writer() as batch:
    for user_id, clicked_articles in user_clicks.items():
        try:
            # keep most recent 20 clicks
            recent = clicked_articles[-20:]

            category_prefs = {
                cat: Decimal(str(count))
                for cat, count in user_categories[user_id].items()
            }
            top_category = max(
                category_prefs,
                key=lambda k: int(category_prefs[k])
            ) if category_prefs else 'general'

            batch.put_item(Item={
                'user_id':              str(user_id),
                'recent_clicks':        recent,
                'category_preferences': category_prefs,
                'top_category':         top_category,
                'total_clicks':         Decimal(str(len(clicked_articles))),
            })
            success += 1
        except Exception as e:
            errors += 1
            print(f"Error for user {user_id}: {e}")

print(f"Updated {success} user profiles in DynamoDB.")
print(f"Errors: {errors}")

# ── verify a sample user ──────────────────────────────────
sample_user = list(user_clicks.keys())[0]
response    = table.get_item(Key={'user_id': sample_user})
item        = response.get('Item', {})
print(f"\nSample user profile ({sample_user}):")
print(f"  recent_clicks  : {item.get('recent_clicks', [])[:3]}")
print(f"  top_category   : {item.get('top_category')}")
print(f"  total_clicks   : {item.get('total_clicks')}")
print("\nupdate_user_profiles.py complete.")