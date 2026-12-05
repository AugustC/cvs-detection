from logger import logger
from dvc.api import DVCFileSystem
from cvs_detection.db import DBManager
from cvs_detection.db.models import Image, Task
import sqlalchemy as sa
import os
import argparse
from dotenv import load_dotenv
from pathlib import Path
from typing import Optional


def get_images_from_source(dbm : DBManager, source_filter: Optional[str]):
    """
        Filter images to get only the ones from the specified source (equipment or phone)

        Parameters:
            source_name (str): The name of the source to filter images by (equipment or phone)
    """

    statement = sa.select(Image.s3_path,
                          Image.cvs,
                          Task.project_id).join(Task.images)

    if source_filter is not None:
        statement = statement.where(Task.source == source_filter)

    df = dbm.execute_query(statement)

    fs = DVCFileSystem()
    for i, row in df.iterrows():
        s3_path = Path(row['s3_path'])
        patient_frame_path = Path(*s3_path.parts[1:])
        class_folder = 'cvs' if row['cvs'] else 'no_cvs'
        local_path = Path("data/raw") / class_folder / patient_frame_path
        fs.get_file(f"s3_data/{row['s3_path']}", local_path)
        if i % 100 == 0:
            logger.info(f"Downloaded {i} images")


if __name__ == "__main__":
    load_dotenv()

    args = argparse.ArgumentParser(description="Get images from S3")
    args.add_argument("--source_filter", type=str, required=False, help="Name of the source to filter images by (equipment or phone)")
    parsed_args = args.parse_args()

    dbm = DBManager(os.getenv("DATABASE_URL"))
    get_images_from_source(dbm, parsed_args.source_filter)
