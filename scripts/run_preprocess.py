from cvs_detection.pipelines.data_preprocessing import DataPreprocessingPipeline
from dotenv import load_dotenv
from cvs_detection.db import DBManager
import os

load_dotenv()

db = DBManager(os.getenv("DATABASE_URL"))
pipeline = DataPreprocessingPipeline(db)
pipeline.run(None)
