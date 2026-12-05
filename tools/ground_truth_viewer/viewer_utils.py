import cv2
import numpy as np


def parse_cvat_color(color: str) -> tuple[int, int, int]:
    value = color.strip().removeprefix("#")
    if len(value) == 3:
        value = "".join(character * 2 for character in value)
    if len(value) != 6:
        raise ValueError(f"Unsupported CVAT label color: {color!r}")
    try:
        return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))
    except ValueError as error:
        raise ValueError(f"Unsupported CVAT label color: {color!r}") from error


def label_mapping(mask_labels: dict) -> dict[int, int]:
    return {
        int(class_index["label_id"]): int(index)
        for index, class_index in mask_labels.get("classes", {}).items()
    }


def class_palette(
    mask_labels: dict,
    label_colors: dict[int, str],
) -> dict[int, tuple[int, int, int]]:
    palette = {}
    for index, class_info in mask_labels.get("classes", {}).items():
        label_id = int(class_info["label_id"])
        if label_id not in label_colors:
            raise ValueError(f"No CVAT color found for label ID {label_id}.")
        palette[int(index)] = parse_cvat_color(label_colors[label_id])
    return palette


def transform_annotations(
    annotations,
    screen_corners: list,
    output_size: tuple[int, int] = (1920, 1080),
):
    if annotations.empty:
        return annotations.copy()

    width, height = output_size
    source_points = np.asarray(screen_corners, dtype=np.float32)
    target_points = np.asarray(
        [(0, 0), (width, 0), (width, height), (0, height)],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source_points, target_points)
    transformed = annotations.copy()
    points = transformed[["x", "y"]].to_numpy(dtype=np.float32)
    points = cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix)
    transformed["x"] = points[:, 0, 0]
    transformed["y"] = points[:, 0, 1]
    return transformed


def colorize_mask(
    mask: np.ndarray,
    palette: dict[int, tuple[int, int, int]],
) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"Expected a single-channel mask, got shape {mask.shape}.")

    colorized = np.zeros((*mask.shape, 3), dtype=np.uint8)
    known_classes = {0, *palette}
    unknown_classes = set(np.unique(mask).tolist()) - known_classes
    if unknown_classes:
        raise ValueError(f"Mask contains unmapped class indices: {sorted(unknown_classes)}")

    for class_index, color in palette.items():
        colorized[mask == class_index] = color
    return colorized


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    palette: dict[int, tuple[int, int, int]],
    alpha: float = 0.45,
) -> np.ndarray:
    if image.ndim != 3 or image.shape[:2] != mask.shape:
        raise ValueError(
            f"Image and mask dimensions do not match: {image.shape} and {mask.shape}."
        )

    colorized = colorize_mask(mask, palette)
    foreground = (mask > 0)[:, :, None]
    blended = image.astype(np.float32).copy()
    blended = np.where(
        foreground,
        blended * (1 - alpha) + colorized.astype(np.float32) * alpha,
        blended,
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def overlay_polygons(
    image: np.ndarray,
    annotations,
    label_to_index: dict[int, int],
    palette: dict[int, tuple[int, int, int]],
    alpha: float = 0.5,
) -> np.ndarray:
    if not 0 <= alpha <= 1:
        raise ValueError(f"Alpha must be between 0 and 1, got {alpha}.")
    if annotations.empty:
        return image.copy()

    overlay = image.copy()
    for annotation_id, points in annotations.groupby("annotation_id", sort=True):
        if len(points) < 3:
            raise ValueError(
                f"Annotation {annotation_id} has fewer than 3 points; "
                "cannot render it as a polygon."
            )

        label_id = int(points["label_id"].iloc[0])
        if label_id not in label_to_index:
            raise ValueError(f"No display class mapping for label ID {label_id}.")
        class_index = label_to_index[label_id]
        if class_index not in palette:
            raise ValueError(f"No display color for class index {class_index}.")

        polygon = np.rint(points[["x", "y"]].to_numpy()).astype(np.int32)
        color = palette[class_index]
        cv2.fillPoly(overlay, [polygon], color=color)

    return cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
