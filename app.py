import json
import boto3
import pandas as pd
import requests
import streamlit as st
import time

# ── page config ───────────────────────────────────────────
st.set_page_config(
    page_title="News Recommender System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'DM Serif Display', serif !important; }
.main-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    padding: 2.5rem 2rem; border-radius: 16px;
    margin-bottom: 2rem; color: white;
}
.main-header h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.8rem; margin: 0; color: white; letter-spacing: -0.5px;
}
.main-header p { color: #94a3b8; font-size: 1rem; margin: 0.5rem 0 0 0; }
.metric-card {
    background: #f8fafc; border: 1px solid #e2e8f0;
    border-radius: 12px; padding: 1.2rem 1.5rem; text-align: center;
}
.metric-card .value { font-size: 2rem; font-weight: 600; color: #0f172a; }
.metric-card .label {
    font-size: 0.8rem; color: #64748b;
    text-transform: uppercase; letter-spacing: 0.05em; margin-top: 0.2rem;
}
.article-card {
    background: white; border: 1px solid #e2e8f0;
    border-left: 4px solid #2563eb; border-radius: 8px;
    padding: 1.2rem 1.5rem; margin-bottom: 0.8rem;
}
.article-card-clicked {
    background: #f0fdf4; border: 1px solid #bbf7d0;
    border-left: 4px solid #16a34a; border-radius: 8px;
    padding: 1.2rem 1.5rem; margin-bottom: 0.8rem;
}
.article-title { font-size: 1rem; font-weight: 600; color: #0f172a; margin-bottom: 0.4rem; line-height: 1.4; }
.article-abstract { font-size: 0.85rem; color: #64748b; line-height: 1.5; margin-bottom: 0.6rem; }
.article-meta { display: flex; gap: 0.5rem; flex-wrap: wrap; align-items: center; }
.badge { display: inline-block; padding: 0.2rem 0.6rem; border-radius: 20px; font-size: 0.72rem; font-weight: 500; text-transform: capitalize; }
.badge-category { background: #dbeafe; color: #1e40af; }
.badge-source   { background: #f1f5f9; color: #475569; }
.badge-clicked  { background: #dcfce7; color: #166534; }
.pipeline-box {
    background: #f8fafc; border: 1px solid #e2e8f0;
    border-radius: 10px; padding: 1rem; text-align: center; height: 100%;
}
.pipeline-box .icon { font-size: 1.8rem; margin-bottom: 0.4rem; }
.pipeline-box .name { font-weight: 600; color: #0f172a; font-size: 0.9rem; }
.pipeline-box .desc { color: #64748b; font-size: 0.75rem; margin-top: 0.2rem; }
.status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
.status-ok    { background: #22c55e; }
.status-warn  { background: #f59e0b; }
.status-error { background: #ef4444; }
.click-hint {
    background: #eff6ff; border: 1px solid #bfdbfe;
    border-radius: 8px; padding: 0.8rem 1rem;
    font-size: 0.85rem; color: #1e40af; margin-bottom: 1rem;
}
.history-item {
    display: inline-block; background: #f1f5f9; border-radius: 6px;
    padding: 0.2rem 0.6rem; font-size: 0.75rem; color: #475569; margin: 0.2rem;
}
</style>
""", unsafe_allow_html=True)

# ── config ────────────────────────────────────────────────
API_URL      = 'https://17c5cqyr6h.execute-api.us-east-1.amazonaws.com'
REC_URL      = f'{API_URL}/recommend'
CLICK_URL    = f'{API_URL}/click'
REGION       = 'us-east-1'
RAW_BUCKET   = 'news-recommender-raw-st126687'
PROC_BUCKET  = 'news-recommender-processed-st126687'
MODEL_BUCKET = 'news-recommender-models-st126687'

SAMPLE_USERS = ['U13740', 'U91836', 'U73700', 'U34670', 'U8125', 'U52780']
SOURCE_LABELS = {
    'microsoft_mind': 'MIND Dataset',
    'newsapi':        'Live News',
    'unknown':        'Unknown',
}

# ── session state ─────────────────────────────────────────
if 'clicked_articles'  not in st.session_state: st.session_state.clicked_articles = {}
if 'current_recs'      not in st.session_state: st.session_state.current_recs = []
if 'current_user'      not in st.session_state: st.session_state.current_user = 'U13740'
if 'last_latency'      not in st.session_state: st.session_state.last_latency = 0

# ── header ────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📰 Personalized News Recommender</h1>
    <p>Data Engineering &amp; MLOps Project — AWS Serverless Pipeline with Real-Time Personalisation</p>
</div>
""", unsafe_allow_html=True)

# ── sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Project Info")
    st.markdown("""
<div style="background:#f1f5f9;border-radius:8px;padding:0.8rem;font-size:0.8rem;color:#475569;margin-bottom:1rem">
    <strong>Stack</strong><br>
    AWS S3 · Glue · DynamoDB<br>
    Lambda · API Gateway · Athena<br>
    scikit-learn · MLflow<br><br>
    <strong>Models Trained</strong><br>
    Popularity Baseline<br>
    SVD Matrix Factorisation<br>
    KNN Content-Based ✓ deployed<br><br>
    <strong>Dataset</strong><br>
    MIND Small + NewsAPI<br>
    94,152 users · 74,653 articles
</div>
""", unsafe_allow_html=True)

    st.markdown("### Quick Test")
    quick_user = st.selectbox("Sample user", SAMPLE_USERS)
    quick_k    = st.slider("Recommendations", 1, 10, 5)
    if st.button("Get Recommendations", type="primary", width="stretch"):
        st.session_state.current_user     = quick_user
        st.session_state.clicked_articles = {}
        st.session_state.current_recs     = []

    st.markdown("---")
    st.markdown("### How personalisation works")
    st.markdown("""
1. Select a user ID
2. View their recommendations
3. **Click any article** to simulate reading it
4. Hit **↺ Refresh** to see recommendations update
5. Results now reflect your reading interest
""")

# ── tabs ──────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯  Live Demo",
    "🏗️  Pipeline",
    "📊  Model Performance",
    "🖥️  System Monitor"
])

# ════════════════════════════════════════════════════════
# TAB 1 — LIVE DEMO
# ════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Personalised Recommendation Demo")

    col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
    with col1:
        user_id = st.text_input("User ID", value=st.session_state.current_user)
    with col2:
        k = st.number_input("# Results", min_value=1, max_value=20, value=5)
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        get_recs = st.button("Recommend →", type="primary", width="stretch")
    with col4:
        st.markdown("<br>", unsafe_allow_html=True)
        refresh = st.button("↺ Refresh", width="stretch")

    if get_recs:
        st.session_state.clicked_articles = {}
        st.session_state.current_user     = user_id
        st.session_state.current_recs     = []

    should_fetch = get_recs or refresh or not st.session_state.current_recs

    if should_fetch:
        with st.spinner("Fetching from AWS API..."):
            try:
                start   = time.time()
                resp    = requests.post(REC_URL, json={'user_id': user_id, 'k': k}, timeout=30)
                elapsed = (time.time() - start) * 1000
                result  = resp.json()
                if resp.status_code == 200:
                    st.session_state.current_recs = result.get('recommendations', [])
                    st.session_state.last_latency = result.get('latency_ms', elapsed)
                    st.session_state.current_user = user_id
                else:
                    st.error(f"API error {resp.status_code}")
            except Exception as e:
                st.error(f"Connection error: {e}")

    # ── click hint ────────────────────────────────────────
    clicked_count = len(st.session_state.clicked_articles)
    if clicked_count == 0:
        st.markdown("""
        <div class="click-hint">
            💡 <strong>Try the personalisation loop:</strong>
            Click any article below, then hit <strong>↺ Refresh</strong>
            to see recommendations update based on your reading interest.
        </div>
        """, unsafe_allow_html=True)
    else:
        items = "".join([
            f'<span class="history-item">✓ {t[:40]}...</span>'
            for t in st.session_state.clicked_articles.values()
        ])
        st.markdown(f"""
        <div class="click-hint" style="background:#f0fdf4;border-color:#bbf7d0;color:#166534">
            ✅ <strong>{clicked_count} article(s) read.</strong>
            Hit <strong>↺ Refresh</strong> to update recommendations.<br>{items}
        </div>
        """, unsafe_allow_html=True)

    # ── metrics ───────────────────────────────────────────
    if st.session_state.current_recs:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f'<div class="metric-card"><div class="value">{len(st.session_state.current_recs)}</div><div class="label">Recommendations</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="value">{st.session_state.last_latency:.0f}ms</div><div class="label">API Latency</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div class="value">{clicked_count}</div><div class="label">Articles Clicked</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown('<div class="metric-card"><div class="value" style="font-size:0.95rem;padding-top:0.5rem">KNN</div><div class="label">Model Used</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"#### Recommended for `{user_id}`")

        # ── article cards ─────────────────────────────────
        for i, article in enumerate(st.session_state.current_recs):
            art_id   = article.get('article_id', '')
            title    = article.get('title', 'Unknown')
            abstract = article.get('abstract', '') or article.get('description', '')
            category = article.get('category', 'general').lower()
            source   = article.get('source', 'unknown')
            is_clicked = art_id in st.session_state.clicked_articles

            card_class    = "article-card-clicked" if is_clicked else "article-card"
            clicked_badge = '<span class="badge badge-clicked">✓ Read</span>' if is_clicked else ''

            card_col, btn_col = st.columns([5, 1])

            with card_col:
                st.markdown(
                    f'<div class="{card_class}">'
                    f'<div class="article-title">#{i+1} &nbsp; {title}</div>'
                    f'<div class="article-abstract">{abstract}</div>'
                    f'<div class="article-meta">'
                    f'<span class="badge badge-category">{category}</span>'
                    f'<span class="badge badge-source">{SOURCE_LABELS.get(source, source)}</span>'
                    f'{clicked_badge}'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            with btn_col:
                st.markdown("<br><br>", unsafe_allow_html=True)
                if not is_clicked:
                    if st.button("👆 Read", key=f"click_{art_id}_{i}", width="stretch"):
                        with st.spinner("Recording..."):
                            try:
                                click_resp = requests.post(
                                    CLICK_URL,
                                    json={"user_id": user_id, "article_id": art_id},
                                    timeout=15
                                )
                                if click_resp.status_code == 200:
                                    st.session_state.clicked_articles[art_id] = title
                                    st.success("Recorded! Hit Refresh.")
                                    st.rerun()
                                else:
                                    st.error("Failed.")
                            except Exception as e:
                                st.error(f"Error: {e}")
                else:
                    st.markdown("✅ Read")
    else:
        st.info("Enter a user ID and click **Recommend →**")

# ════════════════════════════════════════════════════════
# TAB 2 — PIPELINE
# ════════════════════════════════════════════════════════
with tab2:
    st.markdown("### System Architecture")
    st.markdown("End-to-end serverless data pipeline built on AWS — no SageMaker, runs within free tier.")

    stages = [
        ("📡", "NewsAPI", "REST pull every 30 min"),
        ("📦", "AWS S3 Raw", "JSON + TSV storage"),
        ("⚙️", "AWS Glue", "PySpark ETL + Parquet"),
        ("🗄️", "DynamoDB", "Feature store"),
        ("🧠", "scikit-learn", "KNN training"),
        ("🚀", "Lambda + API GW", "Serverless serving"),
    ]
    cols = st.columns(len(stages))
    for col, (icon, name, desc) in zip(cols, stages):
        with col:
            st.markdown(
                f'<div class="pipeline-box">'
                f'<div class="icon">{icon}</div>'
                f'<div class="name">{name}</div>'
                f'<div class="desc">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns(2)

    with left:
        st.markdown("#### Data Flow")
        for step, detail in [
            ("EventBridge",           "Triggers Lambda every 30 minutes"),
            ("Lambda ingest",         "Calls NewsAPI → saves JSON to S3"),
            ("MIND dataset",          "TSV files uploaded to S3 raw bucket"),
            ("Glue Crawler",          "Catalogues raw data schemas"),
            ("Glue ETL job",          "Cleans, deduplicates, writes Parquet"),
            ("sentence-transformers", "Generates article embeddings"),
            ("DynamoDB write",        "Stores embeddings + user vectors"),
        ]:
            st.markdown(f"**{step}** — {detail}")

    with right:
        st.markdown("#### Personalisation Loop")
        for step, detail in [
            ("User clicks article", "POST /click → Lambda click tracker"),
            ("DynamoDB update",     "recent_clicks updated instantly"),
            ("Next recommendation", "POST /recommend → Lambda serving"),
            ("KNN lookup",          "Uses updated recent_clicks as seed"),
            ("Similar articles",    "Returns content similar to clicked"),
            ("Profile evolves",     "Each click refines recommendations"),
        ]:
            st.markdown(f"**{step}** — {detail}")

    st.markdown("<br>")
    st.markdown("#### Cost Analysis")
    st.dataframe(pd.DataFrame({
        "Service":      ["S3", "Lambda", "DynamoDB", "Glue", "API Gateway", "EventBridge", "CloudWatch"],
        "Monthly Cost": ["$0.00", "$0.00", "$0.00", "~$0.04", "$0.00", "$0.00", "$0.00"],
        "Free Tier":    ["✓ 5GB", "✓ 1M req", "✓ 25GB", "✗ No free tier", "✓ 1M req", "✓ Free", "✓ Free"],
    }), width="stretch", hide_index=True)

# ════════════════════════════════════════════════════════
# TAB 3 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Model Evaluation Results")
    st.markdown("Three models trained on MIND Small (276,399 train · 69,100 test interactions). KNN index extended with 64,653 deduplicated NewsAPI articles for live recommendations.")

    st.dataframe(pd.DataFrame({
        "Model":        ["Popularity Baseline", "SVD Matrix Factorisation", "KNN Content-Based ✓"],
        "nDCG@10":      [0.0543, 0.0028, 0.0507],
        "Precision@5":  [0.0160, 0.0020, 0.0140],
        "Recall@10":    [0.0948, 0.0047, 0.0905],
        "Personalised": ["❌ Same for all", "✓ Per user", "✓ Per user + session"],
        "Deployed":     ["No", "No", "✅ Yes"],
    }), width="stretch", hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### nDCG@10")
        st.bar_chart(pd.DataFrame(
            {'nDCG@10': [0.0543, 0.0028, 0.0507]},
            index=['Popularity', 'SVD', 'KNN']
        ))
    with c2:
        st.markdown("#### Recall@10")
        st.bar_chart(pd.DataFrame(
            {'Recall@10': [0.0948, 0.0047, 0.0905]},
            index=['Popularity', 'SVD', 'KNN']
        ))

    st.markdown("#### Why KNN over Popularity Baseline?")
    st.markdown("""
Popularity Baseline scores marginally higher on nDCG@10 (0.054 vs 0.051) but returns
**identical results for every user** — directly contradicting the personalisation goal.

**KNN was chosen because:**
- Different users get different recommendations based on reading history
- Responds to real-time clicks within a session via the /click endpoint
- Uses sentence-transformer embeddings to find semantically similar articles
- Comparable offline metrics with genuine personalisation capability

**Why metrics are low overall:** MIND Small is extremely sparse — users clicked
only 1-3 articles on average. Results are consistent with published MIND baselines for simple models.
""")

# ════════════════════════════════════════════════════════
# TAB 4 — SYSTEM MONITOR
# ════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Live System Status")
    if st.button("🔄 Refresh Status"):
        st.rerun()

    with st.spinner("Checking AWS..."):
        try:
            s3     = boto3.client('s3',        region_name=REGION)
            dynamo = boto3.resource('dynamodb', region_name=REGION)
            lam    = boto3.client('lambda',    region_name=REGION)
            events = boto3.client('events',    region_name=REGION)

            st.markdown("#### S3 Buckets")
            cols = st.columns(3)
            for col, (bucket, label, prefix) in zip(cols, [
                (RAW_BUCKET,   "Raw",       "newsapi/"),
                (PROC_BUCKET,  "Processed", "articles/"),
                (MODEL_BUCKET, "Models",    "registry/"),
            ]):
                with col:
                    try:
                        resp  = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
                        count = resp.get('KeyCount', 0)
                        st.markdown(
                            f'<div class="metric-card">'
                            f'<span class="status-dot status-ok"></span>'
                            f'<strong>{label}</strong><br>'
                            f'<span style="font-size:1.4rem;font-weight:600">{count}</span> '
                            f'<span style="color:#64748b;font-size:0.8rem">files</span>'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                    except Exception as e:
                        st.error(str(e))

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### DynamoDB Tables")
            c1, c2 = st.columns(2)
            for col, tname in [(c1, 'article-embeddings'), (c2, 'user-vectors')]:
                with col:
                    try:
                        total = 0
                        scan_resp = dynamo.Table(tname).scan(Select='COUNT')
                        total += scan_resp.get('Count', 0)
                        while 'LastEvaluatedKey' in scan_resp:
                            scan_resp = dynamo.Table(tname).scan(
                                Select='COUNT',
                                ExclusiveStartKey=scan_resp['LastEvaluatedKey']
                            )
                            total += scan_resp.get('Count', 0)
                        count = total
                        st.markdown(
                            f'<div class="metric-card">'
                            f'<span class="status-dot status-ok"></span>'
                            f'<strong>{tname}</strong><br>'
                            f'<span style="font-size:1.6rem;font-weight:600">{count:,}</span> '
                            f'<span style="color:#64748b;font-size:0.8rem">items</span>'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                    except Exception as e:
                        st.error(str(e))

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### Lambda Functions")
            c1, c2, c3 = st.columns(3)
            for col, fn in [
                (c1, 'news-ingestion-function'),
                (c2, 'news-recommender-serving'),
                (c3, 'news-click-tracker'),
            ]:
                with col:
                    try:
                        cfg   = lam.get_function(FunctionName=fn)['Configuration']
                        state = cfg['State']
                        dot   = 'status-ok' if state == 'Active' else 'status-error'
                        st.markdown(
                            f'<div class="metric-card">'
                            f'<span class="status-dot {dot}"></span>'
                            f'<strong>{fn}</strong><br>'
                            f'<span style="color:#22c55e;font-weight:600">{state}</span><br>'
                            f'<span style="color:#64748b;font-size:0.75rem">{cfg["Runtime"]} · {cfg["MemorySize"]}MB</span>'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                    except Exception as e:
                        st.error(str(e))

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### EventBridge")
            try:
                rule  = events.describe_rule(Name='news-ingestion-schedule')
                state = rule.get('State', 'UNKNOWN')
                dot   = 'status-ok' if state == 'ENABLED' else 'status-warn'
                color = '#22c55e' if state == 'ENABLED' else '#f59e0b'
                st.markdown(
                    f'<div class="metric-card" style="text-align:left">'
                    f'<span class="status-dot {dot}"></span>'
                    f'<strong>news-ingestion-schedule</strong> '
                    f'<span style="color:{color};font-weight:600">{state}</span><br>'
                    f'<span style="color:#64748b;font-size:0.8rem">{rule.get("ScheduleExpression", "")}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            except Exception as e:
                st.error(str(e))

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### Deployed Model")
            # Show static model info since we use version-independent format
            c1, c2, c3, c4 = st.columns(4)
            for col, (val, lbl) in zip([c1, c2, c3, c4], [
                ("KNN Content-Based", "Model"),
                ("0.0507",            "nDCG@10"),
                ("0.0140",            "Precision@5"),
                ("0.0905",            "Recall@10"),
            ]):
                with col:
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<div class="value" style="font-size:1rem;padding-top:0.4rem">{val}</div>'
                        f'<div class="label">{lbl}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
            # Show index size from S3
            try:
                ids_obj = s3.get_object(
                    Bucket=MODEL_BUCKET,
                    Key='registry/knn_article_ids.json'
                )
                article_ids_list = json.loads(ids_obj['Body'].read())
                mind_count   = sum(1 for a in article_ids_list if str(a).startswith('N'))
                newsapi_count = len(article_ids_list) - mind_count
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(
                    f'<div class="metric-card" style="text-align:left">'
                    f'<span class="status-dot status-ok"></span>'
                    f'<strong>KNN Index</strong> — '
                    f'{len(article_ids_list):,} total articles &nbsp;|&nbsp; '
                    f'MIND: {mind_count:,} &nbsp;|&nbsp; '
                    f'NewsAPI: {newsapi_count:,}'
                    f'</div>',
                    unsafe_allow_html=True
                )
            except Exception as e:
                st.warning(f"Could not load index stats: {e}")

        except Exception as e:
            st.error(f"AWS connection error: {e}")

# ── footer ────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    '<div style="text-align:center;color:#94a3b8;font-size:0.8rem;border-top:1px solid #e2e8f0;padding-top:1rem">'
    'Personalized News Recommender · Data Engineering &amp; MLOps · AWS Serverless · KNN with Real-Time Click Tracking'
    '</div>',
    unsafe_allow_html=True
)