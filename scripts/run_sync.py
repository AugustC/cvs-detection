from cvs_detection.integrations.cvat import CVATIntegration
from dotenv import load_dotenv
from cvs_detection.db import DBManager
from cvs_detection.integrations.s3 import S3Integration
from cvs_detection.pipelines.data_ingestion import DataIngestionPipeline
import os

load_dotenv()

cvat = CVATIntegration(
    url=os.getenv("CVAT_URI"),
    username=os.getenv("CVAT_USERNAME"),
    password=os.getenv("CVAT_PASSWORD"),
)

db = DBManager(os.getenv("DATABASE_URL"))
s3 = S3Integration(
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name=os.getenv("AWS_REGION")
)

pipeline = DataIngestionPipeline(cvat, db, s3)
pipeline.run()
