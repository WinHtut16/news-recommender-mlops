# run this locally before presenting to pre-click demo users
import requests
import boto3
from boto3.dynamodb.conditions import Attr
import time

API_URL = 'https://17c5cqyr6h.execute-api.us-east-1.amazonaws.com'

# 🎯 Diverse seeds for better demo (multi-topic user profiles)
DEMO_SEEDS = {
    'U13740': [
        'df64046a2c4dcf1d',  # sports
        '50e8a0f68ba8114d',  # business
        'cc85ff79dbba444f',  # health
        '6aabfda90916fed4',  # news
        'ae49959d9853ddfd',  # travel
    ],
    'U91836': [
        '7390e8dcdd90365c',
        'e660097fbd297eb8',
        '2d007c263f5d16ab',
    ],
    'U73700': [
        '298e47321c182859',
        'cabe27d8b0a6404f',
        'bc25f2b4216c90b2',
    ],
}

def check_newsapi_coverage(dynamodb_table='article-embeddings'):
    print("🔍 Checking NewsAPI coverage in DynamoDB...")

    dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
    table = dynamodb.Table(dynamodb_table)

    count = 0
    page = 0

    response = table.scan(
        FilterExpression=Attr('source').eq('newsapi'),
        Select='COUNT'
    )

    count += response['Count']
    page += 1
    print(f"  Page {page} → +{response['Count']} (Total: {count})")

    while 'LastEvaluatedKey' in response:
        response = table.scan(
            FilterExpression=Attr('source').eq('newsapi'),
            Select='COUNT',
            ExclusiveStartKey=response['LastEvaluatedKey']
        )
        count += response['Count']
        page += 1
        print(f"  Page {page} → +{response['Count']} (Total: {count})")

    print(f" Total NewsAPI articles: {count}\n")
    return count


# ── RUN ─────────────────────────────────────────────
start = time.time()

count = check_newsapi_coverage()

if count == 0:
    print(" No NewsAPI articles found — demo may fail")
else:
    print(" Seeding demo users with clicks...\n")

    total_calls = sum(len(v) for v in DEMO_SEEDS.values())
    done = 0

    for user_id, article_ids in DEMO_SEEDS.items():
        print(f"\n👤 Seeding user {user_id}...")

        for i, aid in enumerate(article_ids, 1):
            try:
                resp = requests.post(
                    f'{API_URL}/click',
                    json={'user_id': user_id, 'article_id': aid},
                    timeout=10
                )

                done += 1

                if resp.status_code == 200:
                    print(f"   [{i}/{len(article_ids)}] ✅ {aid}")
                else:
                    print(f"   [{i}/{len(article_ids)}] ⚠️ {aid} (status {resp.status_code})")

            except Exception as e:
                print(f"   [{i}/{len(article_ids)}] ❌ {aid} (error: {e})")

            print(f"   Progress: {done}/{total_calls} total clicks sent")

        print(f"✔ Finished {user_id}")

    elapsed = time.time() - start
    print(f"\n All demo users seeded successfully in {elapsed:.2f}s")