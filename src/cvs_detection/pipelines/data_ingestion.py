from cvs_detection.db.db import DBManager
from cvs_detection.integrations.cvat import CVATIntegration
from cvs_detection.integrations.s3 import S3Integration
from logger import logger
import os
from cvs_detection.db.models import Task, Image, Annotation, Point, Project, Label
import datetime

class DataIngestionPipeline:
    def __init__(self,
                 cvat : CVATIntegration,
                 db: DBManager,
                 s3: S3Integration,
                 bucket_name: str ='cvs-detection'):
        self.cvat = cvat
        self.db = db
        self.s3 = s3
        self.bucket_name = bucket_name

    def save_points(self, current_shape):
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

    def save_annotations(self, frame, shapes, image_id):
        if not shapes:
            return []
        current_shape = shapes[0]
        while current_shape and current_shape.frame == frame:
            logger.info(f"Saving annotation for frame {frame}...")
            logger.info(f"Polygon with {len(current_shape.points)//2} points")
            self.db.save(
                Annotation(
                    id=current_shape.id,
                    image_id=image_id,
                    label_id=current_shape.label_id,
                )
            )
            self.save_points(current_shape)
            shapes.pop(0)
            if shapes:
                current_shape = shapes[0]
            else:
                current_shape = None
        return shapes

    def save_labels(self, labels):
        for label in labels:
            self.db.save(
                Label(
                    id = label.id,
                    name = label.name,
                    color = label.color,
                    attributes = str(label.attributes)
                )
            )

    def remove_task(self, task):
        logger.info(f"Removing task {task.id}...")
        try:
            images = self.db.get_images(task.id)
            for image in images:
                logger.info(f"Removing image {image.id} from S3...")
                self.s3.delete_file(self.bucket_name, image.s3_path)
                # TODO: Remove Annotations and Points
                self.db.delete(image)
            self.db.delete(Task.from_cvat(task))
        except Exception as e:
            logger.error(f"Error while removing task {task.id}: {e}")
            logger.info("Continuing with next task...")

    def save_image(self, task, frame_id, shapes, cvs_class):
        image = task.get_frame(frame_id)
        image_path = f"{task.project_id}/{task.id}/frame_{frame_id:06d}.png"
        self.s3.upload_file(image, self.bucket_name, image_path)
        image_id = int(f"{task.id}{frame_id}")
        self.db.save(
            Image(
                id=image_id,
                frame=frame_id,
                s3_path=image_path,
                cvs=cvs_class,
                updated_date=task.updated_date,
                task_id=task.id
            ))
        shapes = self.save_annotations(frame_id, shapes, image_id)

    def save_task(self, task):
        logger.info(f"Uploading task {task.id}...")

        metadata = task.get_meta()
        self.db.save(Task.from_cvat(task))

        labels = task.get_labels()
        self.save_labels(labels)

        annotations = task.get_annotations()
        shapes = annotations.shapes
        annotated_frames = set(shape.frame for shape in shapes)

        projects_with_cvs = os.getenv("PROJECT_ID_WITH_CVS", "[]").split(',')
        cvs_class = True if str(task.project_id) in projects_with_cvs else False
        for i in range(metadata["size"]):
            if i not in annotated_frames:
                continue
            logger.info(f"Uploading frame {i}/{metadata['size']} for task {task.id}...")
            self.save_image(task, i, shapes, cvs_class=cvs_class)

    def save_project(self, project):
        local_data = self.db.get_local_data(project)
        if local_data is not None:
            return
        logger.info(f"Saving project {project.id} to local DB...")
        self.db.save(Project.from_cvat(project))

    def is_outdated(self, data):
        local_data = self.db.get_local_data(data)
        if local_data is None or data.updated_date.replace(tzinfo=datetime.timezone.utc) > local_data.updated_date.replace(tzinfo=datetime.timezone.utc):
            logger.info(f"Data ID {data.id} is outdated or not present locally.")
            return True
        return False

    def get_outdated(self, parent_id=None):
        outdated = []
        if parent_id is not None:
            cloud_data = self.cvat.get_tasks(parent_id)
        else:
            raise ValueError("Missing parent_id for tasks")
        # TODO: Add enlighten here to check progress
        for data in cloud_data:
            logger.info(f"ID: {data.id}, Name: {data.name}, Last Updated: {data.updated_date}")
            if self.is_outdated(data):
                outdated.append(data)
        return outdated

    def sync_projects(self, project):
        logger.info(f"Syncing project {project.id}")
        outdated_tasks = self.get_outdated(parent_id=project.id)
        logger.info(f"Found {len(outdated_tasks)} outdated tasks to sync.")
        # TODO: Add enlighten here to check progress
        self.save_project(project)
        for task in outdated_tasks:
            try:
                logger.info(f"Syncing task: {task.name} (ID: {task.id})")
                self.save_task(task)
            except Exception as e:
                logger.error(f"Error while syncing task {task.name} (ID: {task.id}). Exception: {e}")
                self.remove_task(task)

    def run(self):
        logger.info("Starting data ingestion pipeline...")
        projects = self.cvat.get_projects()
        for project in projects:
            self.sync_projects(project)
