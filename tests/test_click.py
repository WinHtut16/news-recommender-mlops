import requests

API_URL   = 'https://17c5cqyr6h.execute-api.us-east-1.amazonaws.com'
CLICK_URL = f'{API_URL}/click'
REC_URL   = f'{API_URL}/recommend'

user_id = 'U13740'

# get initial recommendations
print("=== Before clicking ===")
resp = requests.post(REC_URL, json={'user_id': user_id, 'k': 5})
before = resp.json().get('recommendations', [])
for i, a in enumerate(before, 1):
    print(f"  {i}. [{a['category']}] {a['title'][:60]}")

# simulate clicking article 3
clicked_article = before[2]['article_id']
print(f"\n>>> Clicking article: {before[2]['title'][:50]}")
click_resp = requests.post(
    CLICK_URL,
    json={
        'user_id':    user_id,
        'article_id': clicked_article
    }
)
print(f"Click response: {click_resp.json()}")

# get recommendations after click
print("\n=== After clicking ===")
resp2 = requests.post(REC_URL, json={'user_id': user_id, 'k': 5})
after = resp2.json().get('recommendations', [])
for i, a in enumerate(after, 1):
    print(f"  {i}. [{a['category']}] {a['title'][:60]}")

# check if recommendations changed
before_ids = [a['article_id'] for a in before]
after_ids  = [a['article_id'] for a in after]
changed    = before_ids != after_ids
print(f"\nRecommendations changed: {changed}")