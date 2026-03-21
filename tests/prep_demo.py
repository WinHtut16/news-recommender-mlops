# run this locally before presenting to pre-click a NewsAPI article
import requests

API_URL    = 'https://17c5cqyr6h.execute-api.us-east-1.amazonaws.com'
# use the known NewsAPI article ID from our earlier test
newsapi_id = '2aa3914ebd27a73b'  # Iran/Federal Reserve article
user_id    = 'U13740'

# pre-click the NewsAPI article to set it as seed
requests.post(f'{API_URL}/click', json={
    'user_id':    user_id,
    'article_id': newsapi_id
})
print("Pre-clicked NewsAPI article. U13740 will now get NewsAPI recommendations.")