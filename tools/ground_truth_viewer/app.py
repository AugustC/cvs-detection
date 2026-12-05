import hashlib
import json
import os
from pathlib import Path

import cv2
import pandas as pd
import sqlalchemy as sa
import streamlit as st
from dotenv import load_dotenv
from dvc.api import DVCFileSystem

from cvs_detection.db import DBManager
from cvs_detection.db.models import Annotation, Image, Label, Point, Screen, Task
from viewer_utils import (
    class_palette,
    colorize_mask,
    label_mapping,
    overlay_mask,
    overlay_polygons,
    transform_annotations,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPOSITORY_ROOT / "data" / "ml_dataset"
LOCAL_SOURCE_ROOT = REPOSITORY_ROOT / "s3_data"
ORIGINAL_CACHE_ROOT = Path.home() / ".cache" / "cvs-detection" / "ground_truth_viewer"

load_dotenv(REPOSITORY_ROOT / ".env")


@st.cache_resource
def get_db_manager(database_url: str):
    return DBManager(database_url)


@st.cache_data(ttl=60)
def load_frame_records(database_url: str) -> pd.DataFrame:
    dbm = get_db_manager(database_url)
    statement = (
        sa.select(
            Task.id.label("task_id"),
            Task.name.label("task_name"),
            Image.id.label("image_id"),
            Image.frame,
            Image.s3_path,
            Image.cvs,
            Screen.id.label("screen_id"),
            Screen.extraction_method,
            Screen.top_left_x,
            Screen.top_left_y,
            Screen.top_right_x,
            Screen.top_right_y,
            Screen.bottom_right_x,
            Screen.bottom_right_y,
            Screen.botom_left_x,
            Screen.bottom_left_y,
        )
        .select_from(Image)
        .join(Task, Image.task_id == Task.id)
        .outerjoin(
            Screen,
            sa.and_(
                Screen.task_id == Task.id,
                Screen.project_id == Task.project_id,
            ),
        )
        .order_by(Task.id, Image.frame, Screen.id)
    )
    records = dbm.execute_query(statement)
    if records.empty:
        return records
    records = records.drop_duplicates(subset=["image_id"], keep="last").copy()
    records["classification"] = records["cvs"].map(
        lambda value: "cvs" if bool(value) else "no_cvs"
    )
    return records


@st.cache_data
def load_annotations(database_url: str, image_id: int) -> pd.DataFrame:
    dbm = get_db_manager(database_url)
    statement = (
        sa.select(
            Annotation.id.label("annotation_id"),
            Point.id.label("point_id"),
            Point.x,
            Point.y,
            Label.id.label("label_id"),
            Label.name.label("label_name"),
        )
        .select_from(Annotation)
        .join(Point, Point.annotation_id == Annotation.id)
        .join(Label, Annotation.label_id == Label.id)
        .where(Annotation.image_id == image_id)
        .order_by(Annotation.id, Point.id)
    )
    return dbm.execute_query(statement)


@st.cache_data(ttl=60)
def load_label_colors(database_url: str) -> dict[int, str]:
    dbm = get_db_manager(database_url)
    statement = sa.select(Label.id.label("label_id"), Label.color)
    labels = dbm.execute_query(statement)
    return {
        int(row.label_id): str(row.color)
        for row in labels.itertuples(index=False)
    }


def original_image_path(s3_path: str) -> Path:
    local_path = LOCAL_SOURCE_ROOT / s3_path
    if local_path.is_file():
        return local_path

    suffix = Path(s3_path).suffix or ".png"
    cache_name = hashlib.sha256(s3_path.encode("utf-8")).hexdigest() + suffix
    cached_path = ORIGINAL_CACHE_ROOT / cache_name
    if not cached_path.is_file():
        cached_path.parent.mkdir(parents=True, exist_ok=True)
        filesystem = DVCFileSystem(str(REPOSITORY_ROOT))
        filesystem.get_file(f"s3_data/{s3_path}", str(cached_path))
    return cached_path


@st.cache_data(show_spinner="Fetching original frame from DVC...")
def load_original_image(s3_path: str):
    image_path = original_image_path(s3_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise OSError(f"Could not read original frame: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_rgb_image(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise OSError(f"Could not read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_mask_metadata(mask_dir: Path) -> dict:
    metadata_path = mask_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Mask metadata is missing: {metadata_path}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def main():
    st.set_page_config(page_title="Ground-truth Viewer", layout="wide")
    st.title("Ground-truth Viewer")

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        st.error("DATABASE_URL is required. Set it in the environment or repository .env.")
        st.stop()

    records = load_frame_records(database_url)
    if records.empty:
        st.warning("No image records were found in the database.")
        st.stop()

    class_filter = st.sidebar.selectbox(
        "Classification", ["all", "cvs", "no_cvs"], index=0
    )
    filtered_records = records
    if class_filter != "all":
        filtered_records = records[records["classification"] == class_filter]
    if filtered_records.empty:
        st.warning(f"No patients found for classification '{class_filter}'.")
        st.stop()

    task_ids = sorted(filtered_records["task_id"].unique().tolist())
    task_id = st.sidebar.selectbox("Patient / task ID", task_ids)
    task_records = filtered_records[filtered_records["task_id"] == task_id]
    frame_numbers = sorted(int(frame) for frame in task_records["frame"].unique())
    frame = st.sidebar.select_slider("Frame", options=frame_numbers)
    overlay_alpha = st.sidebar.slider(
        "Polygon fill alpha",
        min_value=0.0,
        max_value=1.0,
        value=0.85,
        step=0.05,
        help="0 shows only the image; 1 shows opaque CVAT polygon colors.",
        key="polygon_fill_alpha",
    )
    selected = task_records[task_records["frame"] == frame].iloc[-1]

    filename = Path(selected["s3_path"]).name
    classification = selected["classification"]
    st.caption(
        f"Task {int(task_id)} · {classification} · frame {frame} · "
        f"{selected['task_name']}"
    )

    original = load_original_image(str(selected["s3_path"]))
    annotations = load_annotations(database_url, int(selected["image_id"]))
    mask_dir = DATASET_ROOT / "mask" / str(task_id)
    mask_path = mask_dir / filename
    processed_path = DATASET_ROOT / classification / str(task_id) / filename
    extraction_method = selected["extraction_method"]
    has_warped_image = (
        extraction_method is not None
        and extraction_method != "full_image"
        and processed_path.is_file()
    )
    warped = load_rgb_image(processed_path) if has_warped_image else None
    has_mask = mask_path.is_file()
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED) if has_mask else None
    if has_mask and mask is None:
        st.error(f"Could not read stored mask: {mask_path}")
    screen_corners = None
    if extraction_method != "full_image":
        corner_values = [
            selected["top_left_x"],
            selected["top_left_y"],
            selected["top_right_x"],
            selected["top_right_y"],
            selected["bottom_right_x"],
            selected["bottom_right_y"],
            selected["botom_left_x"],
            selected["bottom_left_y"],
        ]
        if not any(pd.isna(value) for value in corner_values):
            screen_corners = [
                [corner_values[0], corner_values[1]],
                [corner_values[2], corner_values[3]],
                [corner_values[4], corner_values[5]],
                [corner_values[6], corner_values[7]],
            ]

    metadata = None
    if has_mask:
        try:
            metadata = load_mask_metadata(mask_dir)
        except (OSError, json.JSONDecodeError) as error:
            st.error(f"Could not load stored mask metadata: {error}")

    label_colors = load_label_colors(database_url)
    mask_labels = metadata.get("mask_labels", {}) if metadata else {}
    label_to_index = label_mapping(mask_labels)
    try:
        palette = class_palette(mask_labels, label_colors)
    except ValueError as error:
        st.error(f"Could not map mask labels to CVAT colors: {error}")
        palette = {}

    if metadata:
        classes = mask_labels.get("classes", {})
        if classes:
            class_legend = ", ".join(
                f"{index}: {details['name']}"
                for index, details in classes.items()
            )
            st.caption(f"Mask classes — {class_legend}")

    if annotations.empty:
        original_overlay = original
    else:
        if not metadata:
            fallback_ids = sorted(annotations["label_id"].unique().tolist())
            label_to_index = {
                int(label_id): index
                for index, label_id in enumerate(fallback_ids, start=1)
            }
            fallback_labels = {
                "classes": {
                    str(label_to_index[int(label_id)]): {
                        "label_id": int(label_id),
                    }
                    for label_id in fallback_ids
                }
            }
            try:
                palette = class_palette(fallback_labels, label_colors)
            except ValueError as error:
                st.error(f"Could not map CVAT label colors: {error}")
                palette = {}
        try:
            original_overlay = overlay_polygons(
                original, annotations, label_to_index, palette, alpha=overlay_alpha
            )
        except ValueError as error:
            st.error(f"Could not render original ground truth: {error}")
            original_overlay = original

    overlay_target = warped if warped is not None else (
        original if extraction_method == "full_image" else None
    )
    colored_mask = None
    mask_overlay = None
    if mask is not None:
        if palette:
            try:
                colored_mask = colorize_mask(mask, palette)
            except ValueError as error:
                st.error(f"Could not colorize stored mask: {error}")
            if overlay_target is not None:
                try:
                    mask_overlay = overlay_mask(
                        overlay_target, mask, palette, alpha=overlay_alpha
                    )
                except ValueError as error:
                    st.error(f"Could not overlay stored mask: {error}")

    if warped is not None:
        st.subheader("Warped image with CVAT polygons")
    elif extraction_method == "full_image":
        st.subheader("Full image with CVAT polygons")
    else:
        st.subheader("Warped image with CVAT polygons")
    if overlay_target is None:
        st.warning(f"Warped image not found: {processed_path}")
    elif mask_overlay is not None:
        st.image(mask_overlay, use_container_width=True)
    elif annotations.empty:
        st.image(overlay_target, use_container_width=True)
    elif palette and (warped is None or screen_corners is not None):
        display_annotations = (
            transform_annotations(annotations, screen_corners)
            if warped is not None
            else annotations
        )
        try:
            polygon_overlay = overlay_polygons(
                overlay_target,
                display_annotations,
                label_to_index,
                palette,
                alpha=overlay_alpha,
            )
        except ValueError as error:
            st.error(f"Could not render polygons over the image: {error}")
            st.image(overlay_target, use_container_width=True)
        else:
            st.image(polygon_overlay, use_container_width=True)
    else:
        st.image(overlay_target, use_container_width=True)
        if warped is not None and screen_corners is None:
            st.warning("Screen corners are missing; cannot align polygons with the warped image.")
        elif not palette:
            st.warning("CVAT label colors are unavailable; showing the image without polygon overlay.")

    columns = st.columns(3)
    with columns[0]:
        st.image(original, caption="Original image", use_container_width=True)
    with columns[1]:
        if warped is not None:
            st.image(warped, caption="Warped image", use_container_width=True)
        elif extraction_method == "full_image":
            st.info("This task uses the full image; no separate warped image exists.")
        else:
            st.warning(f"Warped image not found: {processed_path}")
    with columns[2]:
        st.image(
            original_overlay,
            caption="Original image with CVAT polygon ground truth",
            use_container_width=True,
        )

    if colored_mask is not None:
        st.image(
            colored_mask,
            caption="Stored mask using CVAT label colors",
            use_container_width=True,
        )
    elif mask is not None:
        st.image(
            mask,
            caption="Stored mask class indices (CVAT colors unavailable)",
            clamp=True,
        )


if __name__ == "__main__":
    main()
