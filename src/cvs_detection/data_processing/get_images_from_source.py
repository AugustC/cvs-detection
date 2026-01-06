from logger import logger
from src.db import DBManager
import src.db.models as models
import sqlalchemy as sa
import os
from dvc.api import DVCFileSystem


def get_images_from_source(source_name: str):
    """
        Filter images to get only the ones from the specified source (equipment or phone)
    """
    db_manager = DBManager(os.getenv("DATABASE_URL"))

    # Query to get images from the specified source
    statement = sa.select(models.Image.s3_path,
                          models.Image.cvs,
                          models.Task.project_id).join(models.Task.images).where(models.Task.source == source_name)

    df = db_manager.execute_query(statement)

    fs = DVCFileSystem()
    for index, row in df.iterrows():
        logger.info(f"Downloading image {row['s3_path']}")
        output_filename = row['s3_path'].replace('/', '_')

        fs.get_file(f"data/{row['s3_path']}", f"data/{source_name}/{'cvs' if row['cvs'] else 'no_cvs'}/{output_filename}")
