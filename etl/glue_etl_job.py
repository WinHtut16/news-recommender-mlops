import sys
import json
import hashlib
from datetime import datetime
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, FloatType, ArrayType

sc         = SparkContext()
glueContext = GlueContext(sc)
spark      = glueContext.spark_session
job        = Job(glueContext)

RAW_BUCKET  = 's3://news-recommender-raw-st126687'
PROC_BUCKET = 's3://news-recommender-processed-st126687'

print("Loading NewsAPI data...")
newsapi_df = spark.read.option("multiline", "true").json(f'{RAW_BUCKET}/newsapi/')

if 'source' in newsapi_df.columns:
    newsapi_df = newsapi_df.withColumn('source_name', F.col('source.name')).drop('source')

newsapi_clean = newsapi_df.select(
    F.coalesce(F.col('url'),         F.lit('unknown')).alias('article_id_raw'),
    F.coalesce(F.col('title'),       F.lit('')).alias('title'),
    F.coalesce(F.col('description'), F.lit('')).alias('abstract'),
    F.coalesce(F.col('category'),    F.lit('general')).alias('category'),
    F.coalesce(F.col('source_name'), F.lit('unknown')).alias('source'),
    F.coalesce(F.col('publishedAt'), F.lit('')).alias('pub_date'),
    F.coalesce(F.col('fetched_at'),  F.lit('')).alias('fetched_at'),
    F.lit('newsapi').alias('data_source')
)

print("Loading MIND news data...")
mind_news_df = spark.read.option("sep", "\t").option("header", "false").csv(
    f'{RAW_BUCKET}/mind/news/'
).toDF('news_id', 'category', 'subcategory', 'title', 'abstract', 'url', 'title_entities', 'abstract_entities')

mind_clean = mind_news_df.select(
    F.coalesce(F.col('url'), F.col('news_id')).alias('article_id_raw'),
    F.coalesce(F.col('title'),    F.lit('')).alias('title'),
    F.coalesce(F.col('abstract'), F.lit('')).alias('abstract'),
    F.coalesce(F.col('category'), F.lit('general')).alias('category'),
    F.lit('microsoft_mind').alias('source'),
    F.lit('').alias('pub_date'),
    F.lit('').alias('fetched_at'),
    F.lit('mind').alias('data_source')
)

print("Combining data sources...")
combined_df = newsapi_clean.unionByName(mind_clean)

print("Cleaning data...")
cleaned_df = combined_df.filter(
    (F.length(F.col('title')) > 5) &
    (F.col('title') != '') &
    (F.col('title').isNotNull())
)

def make_article_id(title):
    if title:
        return hashlib.sha256(title.encode()).hexdigest()[:16]
    return None

make_id_udf = F.udf(make_article_id, StringType())
cleaned_df  = cleaned_df.withColumn('article_id', make_id_udf(F.col('title')))
cleaned_df  = cleaned_df.dropDuplicates(['article_id'])
cleaned_df  = cleaned_df.withColumn('category', F.lower(F.trim(F.col('category'))))
print(f"Articles after cleaning: {cleaned_df.count()}")

print("Loading MIND behaviors...")
behaviors_df = spark.read.option("sep", "\t").option("header", "false").csv(
    f'{RAW_BUCKET}/mind/behaviors/'
).toDF('impression_id', 'user_id', 'time', 'history', 'impressions')

def parse_clicks(impressions):
    if not impressions:
        return []
    clicked = []
    for item in impressions.split():
        parts = item.split('-')
        if len(parts) == 2 and parts[1] == '1':
            clicked.append(parts[0])
    return clicked

parse_clicks_udf = F.udf(parse_clicks, ArrayType(StringType()))
behaviors_clean  = behaviors_df.withColumn(
    'clicked_articles', parse_clicks_udf(F.col('impressions'))
).select(
    F.col('user_id'),
    F.col('time').alias('interaction_time'),
    F.col('history').alias('reading_history'),
    F.col('clicked_articles')
).filter(F.col('user_id').isNotNull())

print("Loading simulated user logs...")
logs_df    = spark.read.option("multiline", "true").json(f'{RAW_BUCKET}/user-logs/')
logs_clean = logs_df.select(
    F.col('user_id'), F.col('article_id'), F.col('category'),
    F.col('action'), F.col('timestamp'), F.col('session_id')
).filter(F.col('action') == 'click')

print("Building user feature vectors...")
user_category_prefs = logs_clean.groupBy('user_id', 'category').agg(F.count('*').alias('category_count'))
user_vectors        = user_category_prefs.groupBy('user_id').pivot(
    'category', ['business', 'entertainment', 'technology', 'health', 'science']
).agg(F.first('category_count')).fillna(0)

print("Writing Parquet outputs...")
cleaned_df.write.mode('overwrite').parquet(f'{PROC_BUCKET}/articles/')
behaviors_clean.write.mode('overwrite').parquet(f'{PROC_BUCKET}/users/behaviors/')
user_vectors.write.mode('overwrite').parquet(f'{PROC_BUCKET}/users/vectors/')
logs_clean.write.mode('overwrite').parquet(f'{PROC_BUCKET}/users/logs/')

print("ETL complete.")
job.commit()
