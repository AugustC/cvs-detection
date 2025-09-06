class S3Integration:
    def __init__(self, bucket_name):
        self.bucket_name = bucket_name

    def upload_file(self, file_path, object_name):
        print(f"Uploading {file_path} to bucket {self.bucket_name} as {object_name}")
        # Simulate upload
        return True

    def download_file(self, object_name, file_path):
        print(f"Downloading {object_name} from bucket {self.bucket_name} to {file_path}")
        # Simulate download
        return True

    def upload_task(self, task):
        # Placeholder for uploading task data to S3
        print(f"Uploading task {task.get('id')} to S3 bucket {self.bucket_name}")
        # Simulate upload
        # TODO: Upload task metadata, images, and annotations to S3
        # - Use project_id or project_name as bucket name
        # - Create a filepath with info from task (task_id maybe is enough)
        # - Upload images and annotations to the created filepath
        return True
