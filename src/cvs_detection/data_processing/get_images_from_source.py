from logger import logger
from dvc.api import DVCFileSystem
from cvs_detection.db import DBManager
import cvs_detection.db.models as models
import sqlalchemy as sa
import os
import argparse
from dotenv import load_dotenv


def get_images_from_source(source_name: str):
    """
        Filter images to get only the ones from the specified source (equipment or phone)

        Parameters:
            source_name (str): The name of the source to filter images by (equipment or phone)
    """
    db_manager = DBManager(os.getenv("DATABASE_URL"))

    # Query to get images from the specified source
    statement = sa.select(models.Image.s3_path,
                          models.Image.cvs,
                          models.Task.project_id).join(models.Task.images).where(models.Task.source == source_name)

    df = db_manager.execute_query(statement)

    fs = DVCFileSystem()
    for i, row in df.iterrows():
        output_filename = row['s3_path'].replace('/', '_')
        fs.get_file(f"s3_data/{row['s3_path']}", f"data/raw/{'cvs' if row['cvs'] else 'no_cvs'}/{output_filename}")
        if i % 100 == 0:
            logger.info(f"Downloaded {i} images from source {source_name}")


if __name__ == "__main__":
    load_dotenv()

    args = argparse.ArgumentParser(description="Get images from specified source")
    args.add_argument("--source_name", type=str, required=True, help="Name of the source to filter images by (equipment or phone)")
    parsed_args = args.parse_args()

    get_images_from_source(parsed_args.source_name)
