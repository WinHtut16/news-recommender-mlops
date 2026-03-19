import boto3
s3 = boto3.client('s3', region_name='us-east-1')
s3.upload_file(
    'model_knn.pkl',
    'news-recommender-models-st126687',
    'registry/latest_model.pkl'
)
print("KNN deployed.")