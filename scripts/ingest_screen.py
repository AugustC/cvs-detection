from cvs_detection.db.db import DBManager
from cvs_detection.db.models import Screen
from logger import logger
import argparse
import json
import os
from dotenv import load_dotenv

load_dotenv()

def ingest_screen_data(dbm: DBManager, json_filepath: str):
    logger.info(f"Starting ingestion of screen data from {json_filepath}...")
    with open(json_filepath, "r", encoding="utf-8") as file:
        screen_data = json.load(file)
    logger.info(f"Ingesting {len(screen_data)} screen records into the database...")
    for screen in screen_data:
        screen_obj = Screen.from_json(screen)
        dbm.save(screen_obj)
    logger.info("Screen data ingestion completed successfully.")


argparser = argparse.ArgumentParser(description="Ingest screen data from a JSON file into the database.")
argparser.add_argument("json_filepath", type=str, help="Path to the JSON file containing screen data.")

args = argparser.parse_args()
dbm = DBManager(os.getenv("DATABASE_URL"))
ingest_screen_data(dbm, args.json_filepath)
