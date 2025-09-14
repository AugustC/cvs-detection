from logger import logger
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from datetime import timedelta, timezone, datetime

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
        if self.connection:
            return f"Executed query: {query}"
        else:
            return "No active database connection"

    def get_updated_date(self, data):
        #TODO: use isinstance here with class from CVAT
        return datetime(2024, 1, 1, tzinfo=timezone(offset=timedelta()))
        if data.get("type") == "project":
            return self.get_project(data.get("id"))
        elif data.get("type") == "task":
            return self.get_task(data.get("id"))

    def get_project(self, project_id):
        return {"id": project_id, "name": f"Project {project_id}", "updated_date": "2024-01-01"}

    def get_task(self, task_id):
        return {"id": task_id, "name": f"Task {task_id}", "updated_date": "2024-01-01"}

    def save(self, model):
        try:
            logger.info(f"Saving model: {model}")
            with Session(self.engine) as session:
                session.add(model)
                session.commit()
        except Exception as e:
            logger.error(f"Error while saving model {model}. Exception: {e}")
            raise
