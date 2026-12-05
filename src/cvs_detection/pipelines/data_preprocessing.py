import json
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import sqlalchemy as sa
from dvc.api import DVCFileSystem
from logger import logger

from cvs_detection.db import DBManager
from cvs_detection.db.models import Task, Image, Screen, Annotation, Point, Label


class DataPreprocessingPipeline:
    SCREEN_WIDTH = 1920
    SCREEN_HEIGHT = 1080

    def __init__(self,
                 dbm: DBManager):
        self.dbm = dbm

    def _get_images_df(self, filters: Optional[Dict[str,str]]):
        statement = sa.select(Image.s3_path,
                              Image.cvs,
                              Image.id,
                              Task.source,
                              Task.project_id,
                              Task.id.label("task_id"),
                              Screen.extraction_method,
                              Screen.top_left_x,
                              Screen.top_left_y,
                              Screen.top_right_x,
                              Screen.top_right_y,
                              Screen.bottom_right_x,
                              Screen.bottom_right_y,
                              Screen.botom_left_x,
                              Screen.bottom_left_y,
                              ).join(Task.images).join(Screen, sa.and_(Screen.task_id == Task.id, Screen.project_id == Task.project_id))

        if filters is not None:
            if "source" in filters:
                statement.where(Task.source == filters["source"])
            if "method" in filters:
                statement.where(Screen.extraction_method == filters["method"])

        df = self.dbm.execute_query(statement)
        return df

    def _get_label_mapping(self):
        statement = sa.select(Label.id, Label.name).order_by(Label.id)
        labels = self.dbm.execute_query(statement)
        if len(labels) > 255:
            raise ValueError("Single-channel 8-bit masks support at most 255 labels.")

        label_to_index = {}
        classes = {}
        for index, row in enumerate(labels.itertuples(index=False), start=1):
            label_id = int(row.id)
            label_to_index[label_id] = index
            classes[str(index)] = {
                "label_id": label_id,
                "name": row.name,
            }

        return label_to_index, {"background": 0, "classes": classes}

    def _get_screen_transform(self, corners: list):
        destination = np.array(
            [
                (0, 0),
                (self.SCREEN_WIDTH, 0),
                (self.SCREEN_WIDTH, self.SCREEN_HEIGHT),
                (0, self.SCREEN_HEIGHT),
            ],
            dtype=np.float32,
        )
        return cv2.getPerspectiveTransform(
            np.asarray(corners, dtype=np.float32), destination
        )

    def _extract_screen_from_image(self, image_path: Path, corners: list):
        cv2_img = cv2.imread(str(image_path))
        if cv2_img is None:
            raise FileNotFoundError(f"Could not read downloaded image: {image_path}")
        matrix = self._get_screen_transform(corners)
        warped_img = cv2.warpPerspective(
            cv2_img, matrix, (self.SCREEN_WIDTH, self.SCREEN_HEIGHT)
        )
        return cv2.cvtColor(warped_img, cv2.COLOR_BGR2RGB)

    def _create_mask(
        self,
        annotations,
        image_shape: tuple[int, int],
        label_to_index: Dict[int, int],
        screen_corners: Optional[list],
    ):
        mask = np.zeros(image_shape, dtype=np.uint8)
        for annotation_id, points in annotations.groupby("annotation_id", sort=True):
            if len(points) < 3:
                raise ValueError(
                    f"Annotation {annotation_id} has fewer than 3 points; "
                    "cannot rasterize it as a polygon."
                )

            label_id = int(points["label_id"].iloc[0])
            if label_id not in label_to_index:
                raise ValueError(f"No mask class mapping for label ID {label_id}.")

            polygon = np.rint(points[["x", "y"]].to_numpy()).astype(np.int32)
            cv2.fillPoly(mask, [polygon], color=label_to_index[label_id])

        if screen_corners is not None:
            matrix = self._get_screen_transform(screen_corners)
            mask = cv2.warpPerspective(
                mask,
                matrix,
                (self.SCREEN_WIDTH, self.SCREEN_HEIGHT),
                flags=cv2.INTER_NEAREST,
            )
        return mask

    def _download_ground_truth(
        self,
        image_id: int,
        image_shape: tuple[int, int],
        label_to_index: Dict[int, int],
        screen_corners: Optional[list],
    ):
        statement = (
            sa.select(
                Point.x,
                Point.y,
                Annotation.id.label("annotation_id"),
                Label.id.label("label_id"),
            )
            .join(Annotation, Point.annotation_id == Annotation.id)
            .join(Label, Annotation.label_id == Label.id)
            .where(Annotation.image_id == image_id)
            .order_by(Annotation.id, Point.id)
        )
        df = self.dbm.execute_query(statement)
        return self._create_mask(df, image_shape, label_to_index, screen_corners)

    def _write_task_metadata(
        self,
        mask_path: Path,
        task_id: int,
        classification: str,
        label_metadata: dict,
    ):
        task_metadata = {
            "task_id": int(task_id),
            "classification": classification,
            "mask_labels": label_metadata,
        }
        (mask_path / "metadata.json").write_text(
            json.dumps(task_metadata, indent=2), encoding="utf-8"
        )

    def _download_images(
        self,
        df_images,
        label_to_index: Dict[int, int],
        label_metadata: dict,
    ):
        fs = DVCFileSystem()
        for patient, patient_df in df_images.groupby('task_id'):
            logger.info(f"Downloading images for task {patient}...")
            if patient_df['cvs'].nunique() != 1:
                raise ValueError(
                    f"Task {patient} contains images with inconsistent cvs labels."
                )
            class_cvs = 'cvs' if bool(patient_df['cvs'].iloc[0]) else 'no_cvs'
            local_path = Path("data/ml_dataset") / f"{class_cvs}/{patient}"
            local_path.mkdir(parents=True, exist_ok=True)
            mask_path = Path("data/ml_dataset") / "mask" / str(patient)
            mask_path.mkdir(parents=True, exist_ok=True)
            self._write_task_metadata(
                mask_path, patient, class_cvs, label_metadata
            )

            for image in patient_df.itertuples():
                filename = Path(image.s3_path).name
                image_path = local_path / filename
                try:
                    fs.get_file(f"s3_data/{image.s3_path}", image_path)
                except FileNotFoundError:
                    logger.error(f"Could not download image {image.s3_path} for task {patient}. Skipping...")
                    continue
                source_image = cv2.imread(str(image_path))
                if source_image is None:
                    raise FileNotFoundError(f"Could not read downloaded image: {image_path}")
                image_shape = source_image.shape[:2]

                screen_corners = None
                if image.extraction_method != "full_image":
                    screen_corners = [[image.top_left_x, image.top_left_y],
                                     [image.top_right_x, image.top_right_y],
                                     [image.bottom_right_x, image.bottom_right_y],
                                     [image.botom_left_x, image.bottom_left_y]]
                    img = self._extract_screen_from_image(image_path, screen_corners)
                    if not cv2.imwrite(str(image_path), img):
                        raise OSError(f"Could not write transformed image: {image_path}")

                mask = self._download_ground_truth(
                    image.id,
                    image_shape,
                    label_to_index,
                    screen_corners,
                )
                output_mask_path = mask_path / filename
                if not cv2.imwrite(str(output_mask_path), mask):
                    raise OSError(f"Could not write ground-truth mask: {output_mask_path}")


    def run(self, filters : Optional[Dict[str,str]]):

        logger.info("Getting images list from DB")
        df_images = self._get_images_df(filters)
        label_to_index, label_metadata = self._get_label_mapping()

        logger.info("Downloading images to local path")
        self._download_images(df_images, label_to_index, label_metadata)


