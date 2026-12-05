import json

import numpy as np
import pandas as pd
import pytest

from cvs_detection.pipelines.data_preprocessing import DataPreprocessingPipeline


@pytest.fixture
def pipeline():
    return DataPreprocessingPipeline(dbm=None)


def test_create_mask_fills_labeled_polygons(pipeline):
    annotations = pd.DataFrame(
        [
            (1, 10, 1, 1),
            (1, 10, 4, 1),
            (1, 10, 4, 4),
            (1, 10, 1, 4),
            (2, 20, 7, 7),
            (2, 20, 10, 7),
            (2, 20, 10, 10),
            (2, 20, 7, 10),
        ],
        columns=["annotation_id", "label_id", "x", "y"],
    )

    mask = pipeline._create_mask(annotations, (12, 12), {10: 1, 20: 2}, None)

    assert mask.dtype == np.uint8
    assert mask[2, 2] == 1
    assert mask[8, 8] == 2
    assert mask[0, 0] == 0


def test_create_mask_warps_with_image_output_dimensions(pipeline):
    annotations = pd.DataFrame(
        [
            (1, 10, 2, 2),
            (1, 10, 6, 2),
            (1, 10, 6, 6),
            (1, 10, 2, 6),
        ],
        columns=["annotation_id", "label_id", "x", "y"],
    )
    screen_corners = [[0, 0], [9, 0], [9, 9], [0, 9]]

    mask = pipeline._create_mask(
        annotations, (10, 10), {10: 1}, screen_corners
    )

    assert mask.shape == (pipeline.SCREEN_HEIGHT, pipeline.SCREEN_WIDTH)
    assert mask[400, 800] == 1
    assert mask[10, 10] == 0


def test_create_mask_rejects_non_polygon_vertex_count(pipeline):
    annotations = pd.DataFrame(
        [(1, 10, 1, 1), (1, 10, 4, 1)],
        columns=["annotation_id", "label_id", "x", "y"],
    )

    with pytest.raises(ValueError, match="fewer than 3 points"):
        pipeline._create_mask(annotations, (8, 8), {10: 1}, None)


def test_task_metadata_includes_classification_and_mask_labels(pipeline, tmp_path):
    label_metadata = {
        "background": 0,
        "classes": {"1": {"label_id": 10, "name": "target"}},
    }

    pipeline._write_task_metadata(tmp_path, 42, "cvs", label_metadata)

    metadata = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata == {
        "task_id": 42,
        "classification": "cvs",
        "mask_labels": label_metadata,
    }
