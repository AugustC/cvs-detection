# SETUP SCRIPT
# 1. Connect or create database (SQLite for simplicity)
# 2. Create tables for projects, tasks, images, annotations, labels

from cvs_detection.db.models import Base
from sqlalchemy import create_engine

engine = create_engine('sqlite:///cvat.db', echo=True)  # Using SQLite for simplicity
Base.metadata.create_all(engine)
