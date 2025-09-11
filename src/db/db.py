class DBManager:
    def __init__(self):
        self.connection = None

    def connect(self, db_url):
        # Logic to connect to the database
        self.connection = f"Connected to {db_url}"
        return self.connection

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
        # Placeholder for fetching the updated date of a record from the database
        #TODO: use isinstance here with class from CVAT
        if data.get("type") == "project":
            return self.get_project(data.get("id"))
        elif data.get("type") == "task":
            return self.get_task(data.get("id"))

    def get_project(self, project_id):
        # Placeholder for fetching a project from the database
        return {"id": project_id, "name": f"Project {project_id}", "updated_date": "2024-01-01"}

    def get_task(self, task_id):
        # Placeholder for fetching a task from the database
        return {"id": task_id, "name": f"Task {task_id}", "updated_date": "2024-01-01"}

    def save(self, model):
        # Placeholder for saving a generic model to the database
        return f"Saved model {model} to the database"
