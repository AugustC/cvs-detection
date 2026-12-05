import sys
from pathlib import Path

import cv2
import numpy as np

SCREEN_GRABBER = Path(__file__).parents[2] / "tools" / "screen_grabber"
sys.path.insert(0, str(SCREEN_GRABBER))

from annotation_store import JsonLinesAnnotationStore
from image_loader import discover_patients, select_representative_image
from screen_methods import (
    canny_edges,
    extracted_preview,
    hsv_bezel,
    lab_pillarbox,
    lab_pillarbox_variant,
    order_corners,
)


def test_discover_patients_filters_handled(tmp_path):
    (tmp_path / "42" / "patient-a").mkdir(parents=True)
    (tmp_path / "42" / "patient-a" / "frame_000001.png").touch()
    (tmp_path / "42" / "empty").mkdir(parents=True)

    patients = discover_patients(tmp_path)

    assert [patient["patient_id"] for patient in patients] == ["patient-a"]


def test_representative_selection_is_seeded(tmp_path):
    patient_dir = tmp_path / "42" / "patient-a"
    patient_dir.mkdir(parents=True)
    paths = [patient_dir / "frame_000002.png", patient_dir / "frame_000001.png"]
    for path in paths:
        path.touch()
    patient = discover_patients(tmp_path)[0]

    first = select_representative_image(patient, __import__("random").Random(7))
    second = select_representative_image(patient, __import__("random").Random(7))

    assert first == second


def test_json_store_duplicate_and_handled(tmp_path):
    approved = tmp_path / "approved.jsonl"
    skipped = tmp_path / "skipped.jsonl"
    store = JsonLinesAnnotationStore(approved, skipped)
    record = {
        "project_id": 42,
        "patient_id": "patient-a",
        "source": "manual",
        "corners": [{"x": 0, "y": 0}],
    }

    assert store.save_approved(record)
    assert not store.save_approved(record)
    assert "42/patient-a" in store.handled_keys()


def test_order_corners():
    points = np.array([[10, 20], [100, 10], [110, 200], [5, 190]])

    corners = order_corners(points)

    assert corners.tolist() == [[10, 20], [100, 10], [110, 200], [5, 190]]


def test_canny_method_handles_plain_image(tmp_path):
    image_path = tmp_path / "plain.png"
    cv2.imwrite(str(image_path), np.full((100, 100, 3), 127, dtype=np.uint8))

    result = canny_edges(image_path)

    assert result["corners"] is None
    assert result["success"] is False


def test_extracted_preview_perspective_warp():
    image = np.full((200, 300, 3), 127, dtype=np.uint8)
    corners = np.array([[40, 30], [250, 25], [260, 170], [30, 180]], dtype="float32")

    extracted = extracted_preview(image, corners)

    assert extracted is not None
    assert extracted.shape[0] > 0
    assert extracted.shape[1] > 0


def test_hsv_parameters_are_passed(tmp_path):
    image_path = tmp_path / "plain.png"
    cv2.imwrite(str(image_path), np.full((100, 100, 3), 127, dtype=np.uint8))

    result = hsv_bezel(
        image_path,
        approx_epsilon=0.05,
        min_hull_fill_ratio=0.70,
        value_threshold=20,
        saturation_threshold=60,
    )

    assert "preview" in result


def test_lab_parameters_are_passed(tmp_path):
    image_path = tmp_path / "plain.png"
    cv2.imwrite(str(image_path), np.full((100, 100, 3), 127, dtype=np.uint8))
    parameters = {
        "aspect_ratio": 2.0,
        "min_area_ratio": 0.01,
        "max_area_ratio": 0.40,
        "contour_fill_ratio": 0.50,
    }

    primary = lab_pillarbox(image_path, **parameters)
    variant = lab_pillarbox_variant(image_path, **parameters)

    assert "preview" in primary
    assert "preview" in variant
