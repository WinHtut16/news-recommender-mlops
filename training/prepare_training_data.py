import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split

# ── load local data ──────────────────────────────────────
print("Loading local data...")
articles_df    = pd.read_parquet('local_articles.parquet')
behaviors_df   = pd.read_parquet('local_behaviors.parquet')
logs_df        = pd.read_parquet('local_logs.parquet')

print(f"Articles : {len(articles_df)}")
print(f"Behaviors: {len(behaviors_df)}")
print(f"Logs     : {len(logs_df)}")

# ── debug: inspect behaviors ─────────────────────────────
print("\n=== Behaviors sample ===")
print(behaviors_df.head(3).to_string())
print(f"\nclicked_articles dtype: {type(behaviors_df['clicked_articles'].iloc[0])}")
print(f"clicked_articles sample: {behaviors_df['clicked_articles'].iloc[0]}")

# ── build interactions from MIND behaviors ───────────────
print("\nBuilding interactions from MIND behaviors...")
interactions = []

for _, row in behaviors_df.iterrows():
    user_id = str(row['user_id'])
    clicked = row['clicked_articles']

    # handle different types — list, string, or None
    if clicked is None:
        continue

    # if it came back as a string representation of a list
    if isinstance(clicked, str):
        # handle string like "['N55689', 'N12345']"
        try:
            clicked = json.loads(clicked.replace("'", '"'))
        except Exception:
            # handle space-separated string like "N55689 N12345"
            clicked = clicked.strip("[]").replace("'", "").split()

    # if it's a numpy array convert to list
    if hasattr(clicked, 'tolist'):
        clicked = clicked.tolist()

    if not isinstance(clicked, list) or len(clicked) == 0:
        continue

    for article_id in clicked:
        if article_id and str(article_id).strip():
            interactions.append({
                'user_id':   user_id,
                'article_id': str(article_id).strip(),
                'rating':    1.0,
                'source':    'mind_click'
            })

print(f"MIND interactions extracted: {len(interactions)}")

# ── add simulated log clicks ─────────────────────────────
print("Adding simulated log interactions...")
for _, row in logs_df.iterrows():
    interactions.append({
        'user_id':   str(row['user_id']),
        'article_id': str(row['article_id']),
        'rating':    1.0,
        'source':    'simulated_click'
    })

# ── combine and deduplicate ──────────────────────────────
interactions_df = pd.DataFrame(interactions)
interactions_df = interactions_df.drop_duplicates(
    subset=['user_id', 'article_id']
)

print(f"\n=== Interaction summary ===")
print(f"Total interactions : {len(interactions_df)}")
print(f"Unique users       : {interactions_df['user_id'].nunique()}")
print(f"Unique articles    : {interactions_df['article_id'].nunique()}")
print(f"\nBy source:")
print(interactions_df['source'].value_counts())

# ── encode IDs ───────────────────────────────────────────
user_ids    = interactions_df['user_id'].unique()
article_ids = interactions_df['article_id'].unique()

user2idx    = {u: i for i, u in enumerate(user_ids)}
article2idx = {a: i for i, a in enumerate(article_ids)}
idx2user    = {i: u for u, i in user2idx.items()}
idx2article = {i: a for a, i in article2idx.items()}

interactions_df['user_idx']    = interactions_df['user_id'].map(user2idx)
interactions_df['article_idx'] = interactions_df['article_id'].map(article2idx)

# ── train/test split 80/20 ───────────────────────────────
train_df, test_df = train_test_split(
    interactions_df,
    test_size=0.2,
    random_state=42
)

print(f"\nTrain size: {len(train_df)}")
print(f"Test size : {len(test_df)}")

# ── save everything ──────────────────────────────────────
train_df.to_parquet('train_interactions.parquet', index=False)
test_df.to_parquet('test_interactions.parquet',   index=False)

with open('user2idx.json', 'w') as f:
    json.dump(user2idx, f)
with open('article2idx.json', 'w') as f:
    json.dump(article2idx, f)
with open('idx2article.json', 'w') as f:
    json.dump({str(k): v for k, v in idx2article.items()}, f)

print("\nTraining data prepared and saved successfully.")
print(f"Sample MIND user IDs: {list(user2idx.keys())[:5]}")