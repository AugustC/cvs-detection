import boto3
from botocore.exceptions import ClientError, NoCredentialsError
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
        except (ClientError, NoCredentialsError) as e:
            logger.error(f"Failed to upload {file_path} to bucket {bucket}. Exception: {e}")
            raise

    def download_file(self, bucket_name, object_name, file_path):
        logger.info(f"Downloading {object_name} to local path {file_path}")
        try:
            self.s3.download_file(Bucket=bucket_name, Key=object_name, Filename=file_path)
            return True
        except (ClientError, NoCredentialsError) as e:
            logger.error(f"Failed to download {object_name} from bucket {bucket_name}. Exception: {e}")
            raise

    def delete_file(self, bucket_name, object_name):
        print(f"Deleting {object_name} from bucket {bucket_name}")
        try:
            response = self.s3.delete_object(Bucket=bucket_name, Key=object_name)
            logger.info(f"Deletion of {object_name} from bucket {bucket_name} successful")
            return response
        except (ClientError, NoCredentialsError) as e:
            logger.error(f"Failed to delete {object_name} from bucket {bucket_name}. Exception: {e}")
            raise

    def object_exists(self, bucket_name, object_name):
        try:
            self.s3.head_object(Bucket=bucket_name, Key=object_name)
            return True
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code")
            if error_code in {"404", "NoSuchKey", "NotFound"}:
                return False
            logger.error(f"Failed to check existence of {object_name} in {bucket_name}. Exception: {e}")
            raise

    def list_objects(self, bucket_name, prefix):
        paginator = self.s3.get_paginator("list_objects_v2")
        keys = []
        for page in paginator.paginate(Bucket=bucket_name, Prefix=prefix):
            contents = page.get("Contents", [])
            for item in contents:
                key = item.get("Key")
                if key:
                    keys.append(key)
        return keys
