# 📰 Personalized News Recommender System
**Data Engineering & MLOps Project — AWS Serverless Pipeline**

A personalized news recommendation system built on AWS using a fully serverless,
cost-optimized architecture. The system ingests news from NewsAPI and the MIND
dataset, processes it with AWS Glue, trains recommendation models locally, and
serves personalized results via a Lambda + API Gateway endpoint with real-time
click tracking.

---

## Architecture Overview

```
NewsAPI + MIND Dataset
        ↓
EventBridge → Lambda (ingestion) → S3 raw
        ↓
AWS Glue ETL → S3 processed (Parquet)
        ↓
sentence-transformers → DynamoDB feature store
        ↓
scikit-learn training → MLflow → S3 model registry
        ↓
API Gateway → Lambda (serving) → recommendations
        ↓
Lambda (click tracker) → DynamoDB (real-time profile update)
        ↓
CloudWatch monitoring + SQS dead-letter queue
```

---

## Project Structure

```
news-recommender/
├── app.py                        # Streamlit presentation UI
├── config.py                     # Shared configuration
├── requirements.txt              # Python dependencies
├── ingestion/
│   └── lambda_function.py        # NewsAPI ingestion Lambda
├── etl/
│   └── glue_etl_job.py           # AWS Glue PySpark ETL job
├── features/
│   ├── generate_logs.py          # Generate simulated user logs
│   ├── write_embeddings.py       # Write article embeddings to DynamoDB
│   ├── write_user_vectors.py     # Write user vectors to DynamoDB
│   └── load_mind_to_dynamodb.py  # Load MIND articles into DynamoDB
├── training/
│   ├── download_training_data.py # Download processed data from S3
│   ├── prepare_training_data.py  # Build interaction matrix
│   ├── train_models.py           # Train all three models
│   ├── save_best_model.py        # Upload best model to S3
│   ├── rebuild_knn.py            # Rebuild KNN with MIND IDs
│   └── deploy_knn.py             # Deploy KNN as latest model
├── serving/
│   └── lambda_function.py        # Recommendation serving Lambda
├── click_tracker/
│   └── lambda_function.py        # Click tracking Lambda
├── tests/
│   ├── test_end_to_end.py        # Full pipeline test
│   ├── test_api.py               # API endpoint test
│   ├── test_click.py             # Click tracking test
│   ├── full_click_test.py        # Before/after click test
│   ├── verify_dynamodb.py        # DynamoDB verification
│   └── ml_flow_summary.py        # MLflow experiment summary
└── docs/
    └── Data Engineer Proposal.pdf
```

---

## AWS Services Used

| Service | Purpose | Cost |
|---|---|---|
| S3 | Raw, processed, model storage | Free (5GB) |
| Lambda | Ingestion, serving, click tracking | Free (1M req/mo) |
| DynamoDB | Article embeddings + user vectors | Free (25GB) |
| Glue | ETL transformation | ~$0.04/run |
| API Gateway | HTTP API endpoints | Free (1M req/mo) |
| EventBridge | 30-min ingestion schedule | Free |
| CloudWatch | Monitoring + alarms | Free |
| SQS | Dead-letter queue | Free |

**Total monthly cost: ~$0.04**

---

## Setup Instructions

### Prerequisites
- Python 3.11+
- AWS Learner Lab account (or AWS account with appropriate permissions)
- NewsAPI key (free at newsapi.org)
- MIND Small dataset (download from https://msnews.github.io/)

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/news-recommender.git
cd news-recommender
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure AWS credentials
Each Learner Lab session, update your `~/.aws/credentials`:
```
[default]
aws_access_key_id=YOUR_KEY
aws_secret_access_key=YOUR_SECRET
aws_session_token=YOUR_TOKEN
```

### 4. Update config.py
Edit `config.py` with your actual bucket names and API URL.

### 5. Run the Streamlit app
```bash
streamlit run app.py
```

---

## Models

Three models were trained and evaluated on the MIND Small dataset:

| Model | nDCG@10 | Precision@5 | Recall@10 | Personalised |
|---|---|---|---|---|
| Popularity Baseline | 0.0543 | 0.0160 | 0.0948 | ❌ |
| SVD Matrix Factorisation | 0.0028 | 0.0020 | 0.0047 | ✓ |
| **KNN Content-Based** ✓ | **0.0507** | **0.0140** | **0.0905** | **✓ + session** |

KNN was deployed despite slightly lower offline metrics because it supports
real-time session personalisation via click tracking.

---

## API Endpoints

**POST /recommend**
```json
{ "user_id": "U13740", "k": 5 }
```

**POST /click**
```json
{ "user_id": "U13740", "article_id": "N55689" }
```

---

## Dataset

- **MIND Small** (Microsoft News Dataset) — 94,152 users, 65,238 articles
- **NewsAPI** — live news ingested every 30 minutes
- **Simulated user logs** — 1,000 synthetic interactions for testing
