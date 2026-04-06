import boto3
from botocore.exceptions import NoCredentialsError
from logger import logger


class S3Integration:
    def __init__(self, aws_access_key_id=None, aws_secret_access_key=None, region_name=None):
        self.s3 = boto3.client(
            's3',
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            region_name=region_name
        )

    def upload_file(self, image, bucket, file_path):
        logger.info(f"Uploading image to path {file_path}")
        try:
            self.s3.put_object(Bucket=bucket, Key=file_path, Body=image)
            logger.info(f"Upload of {file_path} to bucket {bucket} successful")
        except Exception as e:
            logger.error(f"Failed to upload {file_path} to bucket {bucket}. Exception: {e}")

    def download_file(self, object_name, file_path):
        print(f"Downloading {object_name} from bucket {self.bucket_name} to {file_path}")
        # Simulate download
        return True

    def delete_file(self, bucket_name, object_name):
        print(f"Deleting {object_name} from bucket {bucket_name}")
        try:
            response = self.s3.delete_object(Bucket=bucket_name, Key=object_name)
            logger.info(f"Deletion of {object_name} from bucket {bucket_name} successful")
            return response
        except Exception as e:
            logger.error(f"Failed to delete {object_name} from bucket {bucket_name}. Exception: {e}")
            return None
