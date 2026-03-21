# 📰 Personalized News Recommender System
**Data Engineering & MLOps Project — AWS Serverless Pipeline**

> A fully serverless, cost-optimized personalized news recommendation system built on AWS.
> Ingests live news from NewsAPI and the MIND dataset, processes it with AWS Glue,
> trains content-based recommendation models locally, and serves personalized results
> via a Lambda + API Gateway endpoint with real-time click tracking.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                         │
│   NewsAPI (live, every 30min)   MIND Small   User Logs      │
└──────────────┬──────────────────────┬───────────────────────┘
               │                      │
               ▼                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    INGESTION LAYER                          │
│   EventBridge Scheduler → Lambda → S3 Raw Bucket           │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                  ETL TRANSFORMATION                         │
│   AWS Glue (PySpark) → Clean + Deduplicate → S3 Processed  │
│   sentence-transformers (all-MiniLM-L6-v2) → Embeddings    │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                     FEATURE STORE                           │
│   DynamoDB: article-embeddings   DynamoDB: user-vectors     │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│               OFFLINE TRAINING (Local)                      │
│   Popularity Baseline │ SVD Matrix Factorisation │ KNN ✓   │
│   MLflow experiment tracking → S3 Model Registry           │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                    SERVING LAYER                            │
│   API Gateway → Lambda /recommend → KNN recommendations     │
│   API Gateway → Lambda /click    → DynamoDB profile update  │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                     MONITORING                              │
│   CloudWatch alarms (errors + latency) │ SQS dead-letter   │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
news-recommender/
├── app.py                         # Streamlit presentation UI (4 tabs)
├── config.py                      # Shared AWS configuration
├── requirements.txt               # Python dependencies
├── .gitignore
│
├── ingestion/
│   └── lambda_function.py         # NewsAPI ingestion Lambda (deploy to AWS)
│
├── etl/
│   └── glue_etl_job.py            # AWS Glue PySpark ETL job (deploy to AWS)
│
├── features/
│   ├── generate_logs.py           # Generate initial simulated user logs
│   ├── regenerate_logs.py         # Regenerate logs with real MIND IDs
│   ├── write_embeddings.py        # Write article embeddings to DynamoDB
│   ├── write_user_vectors.py      # Write user vectors to DynamoDB
│   ├── load_mind_to_dynamodb.py   # Load MIND articles into DynamoDB
│   ├── update_user_profiles.py    # Update user profiles from new logs
│   ├── fix_newsapi_gap.py         # Add NewsAPI articles to DynamoDB
│   └── rebuild_knn_proper.py      # Rebuild KNN index with all sources
│
├── training/
│   ├── download_training_data.py  # Download processed data from S3
│   ├── prepare_training_data.py   # Build interaction matrix
│   ├── train_models.py            # Train all three models with MLflow
│   ├── save_best_model.py         # Upload best model to S3 registry
│   ├── rebuild_knn.py             # Rebuild KNN with MIND N-format IDs
│   └── deploy_knn.py              # Deploy specific model as latest
│
├── serving/
│   └── lambda_function.py         # Recommendation serving Lambda (deploy to AWS)
│
├── click_tracker/
│   └── lambda_function.py         # Click tracking Lambda (deploy to AWS)
│
├── tests/
│   ├── test_end_to_end.py         # Full pipeline integration test
│   ├── test_api.py                # API endpoint test
│   ├── test_click.py              # Click tracking test
│   ├── full_click_test.py         # Before/after personalisation test
│   ├── verify_dynamodb.py         # DynamoDB table verification
│   ├── ml_flow_summary.py         # MLflow experiment comparison
│   └── prep_demo.py               # Pre-sets user state for demo
│
└── docs/
    └── Data Engineer Proposal.pdf
```

---

## AWS Services & Cost

| Service | Purpose | Free Tier | Est. Cost |
|---|---|---|---|
| S3 | Raw, processed, model storage | 5 GB | $0.00 |
| Lambda | Ingestion, serving, click tracking | 1M req/mo | $0.00 |
| DynamoDB | Article embeddings + user profiles | 25 GB | $0.00 |
| API Gateway | HTTP API (/recommend + /click) | 1M req/mo | $0.00 |
| Glue | ETL transformation | None | ~$0.04/run |
| EventBridge | 30-min ingestion schedule | Free | $0.00 |
| CloudWatch | Monitoring + alarms | Free | $0.00 |
| SQS | Dead-letter queue | Free | $0.00 |

**Total monthly cost: ~$0.04** (Glue only — all other services within free tier)

---

## Models

Three models trained and evaluated on MIND Small (276,399 train / 69,100 test interactions):

| Model | nDCG@10 | Precision@5 | Recall@10 | Personalised | Deployed |
|---|---|---|---|---|---|
| Popularity Baseline | 0.0543 | 0.0160 | 0.0948 | No — same for all users | No |
| SVD Matrix Factorisation | 0.0028 | 0.0020 | 0.0047 | Yes — per user | No |
| **KNN Content-Based** | **0.0507** | **0.0140** | **0.0905** | **Yes — per user + session** | **Yes** |

**Why KNN over Popularity Baseline?**
Although Popularity scores marginally higher on nDCG@10 (0.054 vs 0.051),
it returns identical results for every user — directly contradicting the
personalisation goal. KNN was chosen because it adapts to real-time user
behaviour via the /click endpoint. In production, online metrics such as
click-through rate would favour KNN despite the offline metric gap.

---

## API Endpoints

**Base URL:** `https://17c5cqyr6h.execute-api.us-east-1.amazonaws.com`

### POST /recommend
```json
{ "user_id": "U13740", "k": 5 }
```

### POST /click
```json
{ "user_id": "U13740", "article_id": "N55689" }
```

---

## Setup

### Prerequisites
- Python 3.11+
- AWS Learner Lab account
- NewsAPI key from [newsapi.org](https://newsapi.org)
- MIND Small dataset from [msnews.github.io](https://msnews.github.io)

### Install dependencies
```bash
pip install -r requirements.txt
```

### Configure AWS credentials
Each new Learner Lab session, update `~/.aws/credentials`:
```ini
[default]
aws_access_key_id=YOUR_KEY
aws_secret_access_key=YOUR_SECRET
aws_session_token=YOUR_TOKEN
```

### Run the Streamlit demo
```bash
streamlit run app.py
```

### Before presenting — run demo prep
```bash
python tests/prep_demo.py
```

---

## Personalisation Loop

```
User clicks article → POST /click → Lambda updates DynamoDB instantly
                                          ↓
User hits Refresh → POST /recommend → KNN uses updated recent_clicks as seed
                                          ↓
                          Returns articles similar to what user just read
```

Each click immediately shifts recommendations within the session.

---

## Known Limitations

| Limitation | Production Fix |
|---|---|
| MIND dataset is from 2019 | Use a current news dataset |
| NewsAPI free tier — only ~89 fresh articles | Upgrade to paid tier or add more sources |
| Models trained offline — no auto-retraining | Add weekly EventBridge retraining trigger (see save_best_model.py) |
| No online A/B evaluation | Implement model variant flag + CloudWatch CTR metric |
| Cold start for new users | Bootstrap with demographic or contextual features |

---

## MLflow Experiment Tracking

```bash
mlflow ui
# Opens at http://127.0.0.1:5000
```