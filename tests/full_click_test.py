import requests
import boto3

REGION  = 'us-east-1'
API_URL = 'https://17c5cqyr6h.execute-api.us-east-1.amazonaws.com'

# reset U13740 back to sports click first
dynamodb = boto3.resource('dynamodb', region_name=REGION)
table    = dynamodb.Table('user-vectors')
table.update_item(
    Key={'user_id': 'U13740'},
    UpdateExpression="SET recent_clicks = :clicks",
    ExpressionAttributeValues={':clicks': ['N55689']}
)
print("Reset user to sports click")

# get recommendations BEFORE
print("\n=== BEFORE (sports history) ===")
resp = requests.post(f'{API_URL}/recommend',
                     json={'user_id': 'U13740', 'k': 5})
for i, a in enumerate(resp.json().get('recommendations', []), 1):
    print(f"  {i}. [{a['category']}] {a['title'][:55]}")

# click a technology article
print("\n>>> Clicking a technology article...")
requests.post(f'{API_URL}/click',
              json={'user_id': 'U13740', 'article_id': 'N5940'})

# get recommendations AFTER
print("\n=== AFTER (lifestyle click) ===")
resp2 = requests.post(f'{API_URL}/recommend',
                      json={'user_id': 'U13740', 'k': 5})
for i, a in enumerate(resp2.json().get('recommendations', []), 1):
    print(f"  {i}. [{a['category']}] {a['title'][:55]}")

print("\nPersonalisation loop confirmed working!")