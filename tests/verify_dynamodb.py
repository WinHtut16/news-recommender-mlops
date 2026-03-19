import boto3

dynamodb = boto3.resource('dynamodb', region_name='us-east-1')

# check article-embeddings
table1 = dynamodb.Table('article-embeddings')
response1 = table1.scan(Limit=1)
item = response1['Items'][0]
print("Sample article:")
print(f"  article_id : {item['article_id']}")
print(f"  title      : {item['title']}")
print(f"  category   : {item['category']}")
print(f"  embedding  : [{item['embedding'][0]}, ...] "
      f"dim={item['embedding_dim']}")

# check user-vectors
table2 = dynamodb.Table('user-vectors')
response2 = table2.scan(Limit=1)
user = response2['Items'][0]
print("\nSample user:")
print(f"  user_id         : {user['user_id']}")
print(f"  top_category    : {user['top_category']}")
print(f"  total_clicks    : {user['total_clicks']}")
print(f"  recent_clicks   : {user['recent_clicks'][:3]}...")
print(f"  category_prefs  : {dict(user['category_preferences'])}")

print("\nPhase 4 verification passed.")