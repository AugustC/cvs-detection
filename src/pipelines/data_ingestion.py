import logger
from src.integrations.cvat import Task, Project, CVATIntegration
from src.integrations.s3 import S3Integration
from src.db.db import DBManager

class DataIngestionPipeline:
    def __init__(self, server_url, username, password):
        assert server_url.startswith("http"), "Server URL must start with http or https"
        assert username, "Username must be provided"
        assert password, "Password must be provided"
        self.server_url = server_url
        self.username = username
        self.password = password

    def save_task(self, task):
        # Placeholder for downloading task
        pass

    def download_task(self, task):
        # Placeholder for saving task to local DB
        pass

    def is_outdated(self, data, db):
        local_data = db.get_updated_date(data)
        if local_data is None or data.updated_date > local_data.updated_date:
            logger.info(f"Data ID {data.id} is outdated or not present locally.")
            return True
        return False

    def get_outdated(self, cvat, db, data_type, parent_id=None):
        outdated = []
        if data_type == "project":
            cloud_data = cvat.get_projects()
        elif data_type == "task" and parent_id is not None:
            cloud_data = cvat.get_tasks(parent_id)
        else:
            raise ValueError("Invalid data_type or missing parent_id for tasks")
        # TODO: Add enlighten here to check progress
        for data in cloud_data:
            logger.info(f"{data_type.capitalize()} ID: {data.id}, Name: {data.name}, Last Updated: {data.updated_date}")
            if self.is_outdated(data, db):
                outdated.append(data)
        return outdated

    def sync_projects(self, cvat, db, s3, project):
        logger.info(f"Syncing project {project.id}")
        outdated_tasks = self.get_outdated(cvat, db, data_type="task", parent_id=project.id)
        logger.info(f"Found {len(outdated_tasks)} outdated tasks to sync.")
        # TODO: Add enlighten here to check progress
        db.save_data(project)
        for task in outdated_tasks:
            logger.info(f"Syncing task: {task.name} (ID: {task.id})")
            task = cvat.download_task(task)
            s3.upload_task(task)
            db.save_task(task)

    def run(self):
        logger.info("Starting data ingestion pipeline...")
        cvat = CVATIntegration(self.server_url, self.username, self.password)
        logger.success("Connected to CVAT server successfully.")
        db = DBManager()
        logger.success("Connected to DBManager successfully.")
        s3 = S3Integration()
        logger.success("Connected to S3Integration successfully.")
        outdated_projects = self.get_outdated(cvat, db, data_type="project")
        logger.info(f"Found {len(outdated_projects)} outdated projects to sync.")
        for project in outdated_projects:
            self.sync_projects(cvat, db, s3, project.id)

