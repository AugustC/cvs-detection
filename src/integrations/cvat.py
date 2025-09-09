from cvat_sdk import make_client

class Task:
    id: int
    name: str
    updated_date: str

class Project:
    id: int
    name: str
    updated_date: str

class CVATIntegration:
    def __init__(self, url, username, password):
        self.url = url
        self.username = username
        self.password = password
        self.client= self.connect()

    def connect(self):
        try:
            client = make_client(host=self.url, credentials=(self.username, self.password))
            return client
        except Exception as e:
            raise ConnectionError(f"Failed to connect to CVAT server: {e}")

    def get_projects(self):
        return self.client.projects.list()

    def get_tasks(self, project_id):
        project = self.client.projects.retrieve(project_id)
        return project.get_tasks()

    def save_image(self, task):
        # Placeholder for saving image to local storage
        pass

    def save_db(self, task):
        # Placeholder for saving metadata to local database
        pass
