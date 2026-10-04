from logger import logger
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
import pandas as pd
from cvs_detection.db.models import Task, Project, Image, Annotation, Point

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
        if self.engine:
            result = pd.read_sql(query, self.engine)
            return result
        else:
            raise RuntimeError("No active database connection")

    def get_images(self, task_id):
        try:
            logger.info(f"Fetching images for task ID: {task_id}")
            with Session(self.engine) as session:
                stmt = select(Image).where(Image.task_id == task_id)
                result = session.execute(stmt).scalars().all()
                return result
        except Exception as e:
            logger.error(f"Error while fetching images for task ID {task_id}. Exception: {e}")
            return []

    def get_image_by_task_frame(self, task_id, frame):
        try:
            logger.info(f"Fetching image for task ID {task_id}, frame {frame}")
            with Session(self.engine) as session:
                stmt = select(Image).where(Image.task_id == task_id, Image.frame == frame)
                return session.execute(stmt).scalars().first()
        except Exception as e:
            logger.error(f"Error while fetching image for task ID {task_id}, frame {frame}. Exception: {e}")
            raise

    def get_image_by_s3_path(self, s3_path):
        try:
            logger.info(f"Fetching image for s3 path: {s3_path}")
            with Session(self.engine) as session:
                stmt = select(Image).where(Image.s3_path == s3_path)
                return session.execute(stmt).scalars().first()
        except Exception as e:
            logger.error(f"Error while fetching image for s3 path {s3_path}. Exception: {e}")
            raise

    def get_tasks(self, project_id):
        try:
            logger.info(f"Fetching tasks for project ID: {project_id}")
            with Session(self.engine) as session:
                stmt = select(Task).where(Task.project_id == project_id)
                result = session.execute(stmt).scalars().all()
                return result
        except Exception as e:
            logger.error(f"Error while fetching tasks for project ID {project_id}. Exception: {e}")
            return []

    def get_orphaned_images(self):
        try:
            logger.info("Fetching orphaned images (no task)")
            with Session(self.engine) as session:
                stmt = select(Image).outerjoin(Task, Image.task_id == Task.id).where(Task.id.is_(None))
                return session.execute(stmt).scalars().all()
        except Exception as e:
            logger.error(f"Error while fetching orphaned images. Exception: {e}")
            raise

    def get_orphaned_annotations(self):
        try:
            logger.info("Fetching orphaned annotations (no image)")
            with Session(self.engine) as session:
                stmt = select(Annotation).outerjoin(Image, Annotation.image_id == Image.id).where(Image.id.is_(None))
                return session.execute(stmt).scalars().all()
        except Exception as e:
            logger.error(f"Error while fetching orphaned annotations. Exception: {e}")
            raise

    def get_orphaned_points(self):
        try:
            logger.info("Fetching orphaned points (no annotation)")
            with Session(self.engine) as session:
                stmt = select(Point).outerjoin(Annotation, Point.annotation_id == Annotation.id).where(Annotation.id.is_(None))
                return session.execute(stmt).scalars().all()
        except Exception as e:
            logger.error(f"Error while fetching orphaned points. Exception: {e}")
            raise

    def delete_points_by_annotation_ids(self, annotation_ids):
        if not annotation_ids:
            return
        try:
            logger.info(f"Deleting points for annotations: {annotation_ids}")
            with Session(self.engine) as session:
                stmt = select(Point).where(Point.annotation_id.in_(annotation_ids))
                points = session.execute(stmt).scalars().all()
                for point in points:
                    session.delete(point)
                session.commit()
        except Exception as e:
            logger.error(f"Error while deleting points for annotations {annotation_ids}. Exception: {e}")
            raise

    def delete_annotations_by_image_ids(self, image_ids):
        if not image_ids:
            return
        try:
            logger.info(f"Deleting annotations for images: {image_ids}")
            with Session(self.engine) as session:
                stmt = select(Annotation).where(Annotation.image_id.in_(image_ids))
                annotations = session.execute(stmt).scalars().all()
                annotation_ids = [annotation.id for annotation in annotations]
                if annotation_ids:
                    points_stmt = select(Point).where(Point.annotation_id.in_(annotation_ids))
                    points = session.execute(points_stmt).scalars().all()
                    for point in points:
                        session.delete(point)
                for annotation in annotations:
                    session.delete(annotation)
                session.commit()
        except Exception as e:
            logger.error(f"Error while deleting annotations for images {image_ids}. Exception: {e}")
            raise

    def delete_images_by_ids(self, image_ids):
        if not image_ids:
            return
        try:
            logger.info(f"Deleting images: {image_ids}")
            with Session(self.engine) as session:
                stmt = select(Image).where(Image.id.in_(image_ids))
                images = session.execute(stmt).scalars().all()
                for image in images:
                    session.delete(image)
                session.commit()
        except Exception as e:
            logger.error(f"Error while deleting images {image_ids}. Exception: {e}")
            raise

    def get_updated_date(self, data):
        logger.info(f"Getting updated date for data: {data}")
        return data.updated_date

    def get_local_data(self, cloud_data):
        logger.info(f"Getting local data for cloud data: {cloud_data.id}")
        if hasattr(cloud_data, 'project_id'):
            # If cloud has project_id attribute, it's a task
            table = Task
        else:
            table = Project
        try:
            with Session(self.engine) as session:
                stmt = select(table).where(table.id == cloud_data.id)
                result = session.execute(stmt).first()
                return result[0]
        except Exception as e:
            logger.error(f"Error while fetching local data for cloud data {cloud_data}. Exception: {e}")
            return None

    def save(self, model):
        try:
            logger.info(f"Saving model: {model}")
            with Session(self.engine) as session:
                session.merge(model)
                session.commit()
        except Exception as e:
            logger.error(f"Error while saving model {model}. Exception: {e}")
            raise

    def delete(self, model):
        try:
            logger.info(f"Deleting model: {model}")
            with Session(self.engine) as session:
                session.delete(model)
                session.commit()
        except Exception as e:
            logger.error(f"Error while deleting model {model}. Exception: {e}")
            raise
