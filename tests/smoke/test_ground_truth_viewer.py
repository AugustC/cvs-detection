import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2] / "tools" / "ground_truth_viewer"),
)

from viewer_utils import (
    class_palette,
    colorize_mask,
    label_mapping,
    overlay_mask,
    overlay_polygons,
    parse_cvat_color,
    transform_annotations,
)


@pytest.fixture
def mask_labels():
    return {
        "background": 0,
        "classes": {
            "1": {"label_id": 12, "name": "target"},
            "2": {"label_id": 24, "name": "other"},
        },
    }


def test_class_mapping_and_mask_colorization(mask_labels):
    label_colors = {12: "#ff0000", 24: "#00ff80"}
    palette = class_palette(mask_labels, label_colors)
    mask = np.array([[0, 1], [2, 0]], dtype=np.uint8)

    colorized = colorize_mask(mask, palette)

    assert colorized.shape == (2, 2, 3)
    assert tuple(colorized[0, 0]) == (0, 0, 0)
    assert tuple(colorized[0, 1]) == (255, 0, 0)
    assert tuple(colorized[1, 0]) == (0, 255, 128)
    assert label_mapping(mask_labels) == {12: 1, 24: 2}


def test_parse_cvat_color_accepts_short_hex():
    assert parse_cvat_color("#0fA") == (0, 255, 170)


def test_mask_overlay_preserves_background_and_blends_foreground(mask_labels):
    palette = class_palette(mask_labels, {12: "#ff0000", 24: "#00ff80"})
    image = np.full((3, 3, 3), 100, dtype=np.uint8)
    mask = np.zeros((3, 3), dtype=np.uint8)
    mask[1, 1] = 1

    transparent = overlay_mask(image, mask, palette, alpha=0)
    opaque = overlay_mask(image, mask, palette, alpha=1)

    assert np.array_equal(transparent[1, 1], image[1, 1])
    assert tuple(opaque[1, 1]) == palette[1]
    assert np.array_equal(opaque[0, 0], image[0, 0])


def test_polygon_overlay_draws_gt_in_expected_class_color(mask_labels):
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    annotations = pd.DataFrame(
        [
            (1, 12, 1, 1),
            (1, 12, 7, 1),
            (1, 12, 7, 7),
            (1, 12, 1, 7),
        ],
        columns=["annotation_id", "label_id", "x", "y"],
    )
    palette = class_palette(mask_labels, {12: "#ff0000", 24: "#00ff80"})

    result = overlay_polygons(
        image, annotations, label_mapping(mask_labels), palette, alpha=1
    )

    assert tuple(result[3, 3]) == palette[1]
    assert np.array_equal(result[0, 0], image[0, 0])


def test_polygon_overlay_alpha_controls_blending(mask_labels):
    image = np.full((10, 10, 3), 100, dtype=np.uint8)
    annotations = pd.DataFrame(
        [
            (1, 12, 1, 1),
            (1, 12, 7, 1),
            (1, 12, 7, 7),
            (1, 12, 1, 7),
        ],
        columns=["annotation_id", "label_id", "x", "y"],
    )
    palette = class_palette(mask_labels, {12: "#ff0000", 24: "#00ff80"})

    transparent = overlay_polygons(
        image, annotations, label_mapping(mask_labels), palette, alpha=0
    )
    visible_fill = overlay_polygons(
        image, annotations, label_mapping(mask_labels), palette, alpha=0.85
    )
    opaque = overlay_polygons(
        image, annotations, label_mapping(mask_labels), palette, alpha=1
    )

    assert np.array_equal(transparent, image)
    assert not np.array_equal(visible_fill[3, 3], image[3, 3])
    assert tuple(opaque[3, 3]) == palette[1]


def test_transform_annotations_maps_points_to_warped_dimensions():
    annotations = pd.DataFrame(
        [(1, 12, 2, 2)],
        columns=["annotation_id", "label_id", "x", "y"],
    )

    transformed = transform_annotations(
        annotations,
        [[0, 0], [9, 0], [9, 9], [0, 9]],
    )

    assert transformed.loc[0, "x"] == pytest.approx(1920 * 2 / 9)
    assert transformed.loc[0, "y"] == pytest.approx(1080 * 2 / 9)


def test_transformed_polygon_is_filled_on_warped_image(mask_labels):
    annotations = pd.DataFrame(
        [
            (1, 12, 2, 2),
            (1, 12, 6, 2),
            (1, 12, 6, 6),
            (1, 12, 2, 6),
        ],
        columns=["annotation_id", "label_id", "x", "y"],
    )
    transformed = transform_annotations(
        annotations,
        [[0, 0], [9, 0], [9, 9], [0, 9]],
        output_size=(20, 20),
    )
    palette = class_palette(mask_labels, {12: "#ff0000", 24: "#00ff80"})

    rendered = overlay_polygons(
        np.zeros((20, 20, 3), dtype=np.uint8),
        transformed,
        label_mapping(mask_labels),
        palette,
        alpha=1,
    )

    assert tuple(rendered[8, 8]) == palette[1]


def test_mask_overlay_rejects_mismatched_dimensions(mask_labels):
    with pytest.raises(ValueError, match="dimensions do not match"):
        overlay_mask(
            np.zeros((3, 3, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.uint8),
            class_palette(mask_labels, {12: "#ff0000", 24: "#00ff80"}),
        )
