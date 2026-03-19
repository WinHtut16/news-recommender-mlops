# import requests
# import json

# # paste your API Gateway URL here
# API_URL = 'https://17c5cqyr6h.execute-api.us-east-1.amazonaws.com/recommend'

# payload = {
#     'user_id': 'U91836',
#     'k': 5
# }

# response = requests.post(
#     API_URL,
#     json=payload,
#     headers={'Content-Type': 'application/json'}
# )

# print(f"Status: {response.status_code}")
# result = response.json()
# print(f"Model used: {result.get('model_type')}")
# print(f"Total recommendations: {result.get('total')}")
# print("\nRecommendations:")
# for i, article in enumerate(result.get('recommendations', []), 1):
#     print(f"  {i}. [{article['category']}] {article['title']}")
#     print(f"     Source: {article['source']}")
import requests

API_URL = 'https://17c5cqyr6h.execute-api.us-east-1.amazonaws.com/recommend'

test_users = ['U13740', 'U91836', 'U73700', 'user_004']

for user in test_users:
    response = requests.post(API_URL, json={'user_id': user, 'k': 3})
    result = response.json()
    print(f"\n{user}: {result.get('total')} recommendations")
    for i, a in enumerate(result.get('recommendations', []), 1):
        print(f"  {i}. [{a['category']}] {a['title'][:60]}")