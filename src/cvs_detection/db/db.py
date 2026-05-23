from logger import logger
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
import pandas as pd
from cvs_detection.db.models import Task, Project, Image

class DBManager:
    def __init__(self, db_url):
        self.engine = self.connect(db_url)

    def connect(self, db_url):
        # Logic to connect to the database
        logger.info(f"Connecting to database at {db_url}...")
        engine = create_engine(db_url)
        return engine

    def disconnect(self):
        # Logic to disconnect from the database
        self.connection = None
        return "Disconnected"

    def execute_query(self, query):
        # Logic to execute a database query
        if self.engine:
            result = pd.read_sql(query, self.engine)
            return result
        else:
            raise RuntimeError("No active database connection")

    def get_images(self, task_id):
        try:
            logger.info(f"Fetching images for task ID: {task_id}")
            with Session(self.engine) as session:
                stmt = select(Image).where(Image.task_id == task_id)
                result = session.execute(stmt).scalars().all()
                return result
        except Exception as e:
            logger.error(f"Error while fetching images for task ID {task_id}. Exception: {e}")
            return []

    def get_tasks(self, project_id):
        try:
            logger.info(f"Fetching tasks for project ID: {project_id}")
            with Session(self.engine) as session:
                stmt = select(Task).where(Task.project_id == project_id)
                result = session.execute(stmt).scalars().all()
                return result
        except Exception as e:
            logger.error(f"Error while fetching tasks for project ID {project_id}. Exception: {e}")
            return []

    def get_updated_date(self, data):
        logger.info(f"Getting updated date for data: {data}")
        return data.updated_date

    def get_local_data(self, cloud_data):
        logger.info(f"Getting local data for cloud data: {cloud_data.id}")
        if hasattr(cloud_data, 'project_id'):
            # If cloud has project_id attribute, it's a task
            table = Task
        else:
            table = Project
        try:
            with Session(self.engine) as session:
                stmt = select(table).where(table.id == cloud_data.id)
                result = session.execute(stmt).first()
                return result[0]
        except Exception as e:
            logger.error(f"Error while fetching local data for cloud data {cloud_data}. Exception: {e}")
            return None

    def save(self, model):
        try:
            logger.info(f"Saving model: {model}")
            with Session(self.engine) as session:
                session.add(model)
                session.commit()
        except Exception as e:
            logger.error(f"Error while saving model {model}. Exception: {e}")
            raise

    def delete(self, model):
        try:
            logger.info(f"Deleting model: {model}")
            with Session(self.engine) as session:
                session.delete(model)
                session.commit()
        except Exception as e:
            logger.error(f"Error while deleting model {model}. Exception: {e}")
            raise
