import json
import boto3
from datetime import datetime, timezone

DYNAMO_TABLE_USERS    = 'user-vectors'
DYNAMO_TABLE_ARTICLES = 'article-embeddings'
REGION                = 'us-east-1'
MAX_RECENT_CLICKS     = 20

def lambda_handler(event, context):
    try:
        if isinstance(event.get('body'), str):
            body = json.loads(event['body'])
        elif isinstance(event.get('body'), dict):
            body = event['body']
        else:
            body = event

        user_id    = body.get('user_id')
        article_id = body.get('article_id')

        if not user_id or not article_id:
            return {
                'statusCode': 400,
                'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
                'body': json.dumps({'error': 'user_id and article_id are required'})
            }

        dynamodb       = boto3.resource('dynamodb', region_name=REGION)
        articles_table = dynamodb.Table(DYNAMO_TABLE_ARTICLES)
        art_response   = articles_table.get_item(Key={'article_id': str(article_id)})
        article        = art_response.get('Item', {})
        category       = article.get('category', 'general')

        users_table   = dynamodb.Table(DYNAMO_TABLE_USERS)
        user_response = users_table.get_item(Key={'user_id': str(user_id)})
        user_profile  = user_response.get('Item')

        if user_profile:
            recent_clicks = list(user_profile.get('recent_clicks', []))
            if article_id in recent_clicks:
                recent_clicks.remove(article_id)
            recent_clicks.insert(0, article_id)
            recent_clicks = recent_clicks[:MAX_RECENT_CLICKS]

            from decimal import Decimal
            category_prefs = dict(user_profile.get('category_preferences', {}))
            current        = int(category_prefs.get(category, 0))
            category_prefs[category] = Decimal(str(current + 1))
            top_category   = max(category_prefs, key=lambda k: int(category_prefs[k]))

            users_table.update_item(
                Key={'user_id': str(user_id)},
                UpdateExpression="SET recent_clicks = :clicks, category_preferences = :prefs, top_category = :top, last_updated = :ts",
                ExpressionAttributeValues={
                    ':clicks': recent_clicks,
                    ':prefs':  category_prefs,
                    ':top':    top_category,
                    ':ts':     datetime.now(timezone.utc).isoformat()
                }
            )
        else:
            from decimal import Decimal
            users_table.put_item(Item={
                'user_id':               str(user_id),
                'recent_clicks':         [article_id],
                'category_preferences':  {category: Decimal('1')},
                'top_category':          category,
                'total_clicks':          Decimal('1'),
                'last_updated':          datetime.now(timezone.utc).isoformat()
            })
            top_category = category

        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps({
                'user_id':      user_id,
                'article_id':   article_id,
                'category':     category,
                'top_category': top_category,
                'message':      'Click recorded successfully'
            })
        }
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'statusCode': 500,
            'headers': {'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*'},
            'body': json.dumps({'error': str(e)})
        }
