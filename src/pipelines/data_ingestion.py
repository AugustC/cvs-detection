from logger import logger
import os
from src.db.models import Task, Image, Annotation, Point, Project
import uuid

class DataIngestionPipeline:
    def __init__(self, cvat, db, s3, bucket_name='cvs-detection'):
        self.cvat = cvat
        self.db = db
        self.s3 = s3
        self.bucket_name = bucket_name

    def _save_annotations(self, frame, shapes, image_id):
        if not shapes:
            return []
        current_shape = shapes[0]
        while current_shape and current_shape.frame == frame:
            logger.info(f"Saving annotation for frame {frame}...")
            logger.info(f"Polygon with {len(current_shape.points)//2} points")
            annotation = Annotation(
                annotation_id=current_shape.id,
                image_id=image_id,
                label_id=current_shape.label_id,
            )
            self.db.save(annotation)
            points = current_shape.points.copy()
            while points and len(points) >= 2:
                x = points.pop(0)
                y = points.pop(0)
                self.db.save(
                    Point(
                        x=x,
                        y=y,
                        annotation_id=current_shape.id
                    ))
            shapes.pop(0)
            if shapes:
                current_shape = shapes[0]
            else:
                current_shape = None
        return shapes

    def save_task(self, task):
        logger.info(f"Uploading task {task.id}...")
        metadata = task.get_meta()
        self.db.save(Task.from_cvat(task))
        annotations = task.get_annotations()
        shapes = annotations.shapes
        #TODO: Save Labels
        for i in range(metadata["size"]):
            logger.info(f"Uploading frame {i+1}/{metadata['size']} for task {task.id}...")
            image = task.get_frame(i)
            image_path = f"{task.project_id}/{task.id}/frame_{i:06d}.png"
            self.s3.upload_file(image, self.bucket_name, image_path)
            # TODO: Create image_id to pass to save_annotations
            image_id = int(f"{task.id}{i}")
            self.db.save(
                Image(
                    id=image_id,
                    frame=i,
                    s3_path=image_path,
                    cvs=True if task.project_id == os.getenv("PROJECT_ID_WITH_CVS") else False,
                    updated_date=task.updated_date,
                    task_id=task.id
                ))
            shapes = self._save_annotations(i, shapes, image_id)

    def save_project(self, project):
        self.db.save(Project.from_cvat(project))

    def is_outdated(self, data):
        local_data = self.db.get_updated_date(data)
        print(f"Local data: {local_data}, Cloud data: {data.updated_date}")
        if local_data is None or data.updated_date > local_data:
            logger.info(f"Data ID {data.id} is outdated or not present locally.")
            return True
        return False

    def get_outdated(self, data_type, parent_id=None):
        outdated = []
        if data_type == "project":
            cloud_data = self.cvat.get_projects()
        elif data_type == "task" and parent_id is not None:
            cloud_data = self.cvat.get_tasks(parent_id)
        else:
            raise ValueError("Invalid data_type or missing parent_id for tasks")
        # TODO: Add enlighten here to check progress
        for data in cloud_data:
            logger.info(f"{data_type.capitalize()} ID: {data.id}, Name: {data.name}, Last Updated: {data.updated_date}")
            if self.is_outdated(data):
                outdated.append(data)
        return outdated

    def sync_projects(self, project):
        logger.info(f"Syncing project {project.id}")
        outdated_tasks = self.get_outdated(data_type="task", parent_id=project.id)
        logger.info(f"Found {len(outdated_tasks)} outdated tasks to sync.")
        # TODO: Add enlighten here to check progress
        self.save_project(project)
        for task in outdated_tasks:
            logger.info(f"Syncing task: {task.name} (ID: {task.id})")
            self.save_task(task)

    def run(self):
        logger.info("Starting data ingestion pipeline...")
        outdated_projects = self.get_outdated(data_type="project")
        logger.info(f"Found {len(outdated_projects)} outdated projects to sync.")
        for project in outdated_projects:
            self.sync_projects(project)

