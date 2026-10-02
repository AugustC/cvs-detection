from cvat_sdk import make_client
from cvat_sdk.core.proxies.tasks import Task
from cvat_sdk.core.proxies.projects import Project
from cvat_sdk.core.client import Client
from logger import logger

class CVATIntegration:
    def __init__(self, url, username, password):
        self.url = url
        self.username = username
        self.password = password
        self.client= self.connect()

    def connect(self) -> Client:
        try:
            client = make_client(host=self.url, credentials=(self.username, self.password))
            logger.info("Connected to CVAT server successfully.")
            return client
        except Exception as e:
            raise ConnectionError(f"Failed to connect to CVAT server: {e}")

    def get_projects(self) -> Project:
        return self.client.projects.list()

    def get_tasks(self, project_id : int) -> list[Task]:
        project = self.client.projects.retrieve(project_id)
        return project.get_tasks()
