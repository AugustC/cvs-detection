import cv2
import numpy as np


def order_corners(points):
    points = np.asarray(points, dtype="float32").reshape(-1, 2)
    if len(points) != 4:
        return None
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    return np.array([
        points[np.argmin(sums)],
        points[np.argmin(diffs)],
        points[np.argmax(sums)],
        points[np.argmax(diffs)],
    ], dtype="float32")


def contour_preview(image, corners=None, contours=None):
    preview = image.copy()
    preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
    preview_cv = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
    if contours:
        cv2.drawContours(preview_cv, contours, -1, (0, 255, 0), 2)
    if corners is not None:
        pts = np.asarray(corners, dtype="int32").reshape((-1, 1, 2))
        cv2.polylines(preview_cv, [pts], True, (0, 255, 0), 3)
    return cv2.cvtColor(preview_cv, cv2.COLOR_BGR2RGB)


def extracted_preview(image, corners):
    if corners is None:
        return None
    try:
        points = np.asarray(corners, dtype="float32").reshape(4, 2)
    except (TypeError, ValueError):
        return None
    tl, tr, br, bl = points
    width = int(max(
        np.linalg.norm(br - bl),
        np.linalg.norm(tr - tl),
    ))
    height = int(max(
        np.linalg.norm(tr - br),
        np.linalg.norm(tl - bl),
    ))
    if width < 1 or height < 1:
        return None
    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ], dtype="float32")
    matrix = cv2.getPerspectiveTransform(points, destination)
    warped = cv2.warpPerspective(image, matrix, (width, height))
    return cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)


def lab_pillarbox(
    image_path,
    l_threshold=45,
    n_candidates=5,
    aspect_ratio=1.6,
    min_area_ratio=0.015,
    max_area_ratio=0.30,
    contour_fill_ratio=0.45,
):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = cv2.split(lab)[0]
    _, mask = cv2.threshold(lightness, l_threshold, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)),
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (15, 25)),
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = image.shape[0] * image.shape[1]
    bars = []
    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if not min_area_ratio * area <= contour_area <= max_area_ratio * area:
            continue
        _, (rw, rh), _ = cv2.minAreaRect(contour)
        long_side, short_side = max(rw, rh), min(rw, rh)
        box_area = rw * rh
        if short_side > 0 and long_side / short_side > aspect_ratio:
            if box_area > 0 and contour_area / box_area > contour_fill_ratio:
                bars.append((contour_area, contour))
    bars.sort(key=lambda item: item[0], reverse=True)
    if len(bars) < 2:
        return {"success": False, "corners": None,
                "preview": contour_preview(image, contours=contours),
                "intermediates": {"mask": mask}}
    hull = cv2.convexHull(np.vstack([bars[0][1], bars[1][1]]))
    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.03 * peri, True)
    points = approx.reshape(-1, 2) if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(hull))
    corners = order_corners(points)
    return {"success": corners is not None, "corners": corners,
            "preview": contour_preview(image, corners, contours),
            "extracted_preview": extracted_preview(image, corners),
            "intermediates": {"mask": mask}}


def lab_pillarbox_variant(
    image_path,
    l_threshold=45,
    n_candidates=5,
    aspect_ratio=1.6,
    min_area_ratio=0.015,
    max_area_ratio=0.30,
    contour_fill_ratio=0.45,
):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = cv2.split(lab)[0]
    _, mask = cv2.threshold(lightness, l_threshold, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (15, 25)),
    )
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    image_area = image.shape[0] * image.shape[1]
    corners = None
    for contour in contours[:n_candidates]:
        contour_area = cv2.contourArea(contour)
        if not min_area_ratio * image_area <= contour_area <= max_area_ratio * image_area:
            continue
        hull = cv2.convexHull(contour)
        rect = cv2.minAreaRect(hull)
        _, (rect_width, rect_height), _ = rect
        long_side = max(rect_width, rect_height)
        short_side = min(rect_width, rect_height)
        box_area = rect_width * rect_height
        if short_side <= 0 or long_side / short_side <= aspect_ratio:
            continue
        if box_area <= 0 or cv2.contourArea(hull) / box_area <= contour_fill_ratio:
            continue
        peri = cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, 0.03 * peri, True)
        points = approx.reshape(-1, 2) if len(approx) == 4 else cv2.boxPoints(
            cv2.minAreaRect(hull)
        )
        corners = order_corners(points)
        if corners is not None:
            break
    return {
        "success": corners is not None,
        "corners": corners,
        "preview": contour_preview(image, corners, contours),
        "extracted_preview": extracted_preview(image, corners),
        "intermediates": {"mask": mask},
    }


def hsv_bezel(
    image_path,
    n_candidates=5,
    approx_epsilon=0.02,
    min_hull_fill_ratio=0.85,
    value_threshold=10,
    saturation_threshold=50,
):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    _, saturation, value = cv2.split(hsv)
    white_bezel = (
        (value > value_threshold)
        & (saturation < saturation_threshold)
    )
    mask = np.uint8((~white_bezel) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    corners = None
    area = image.shape[0] * image.shape[1]
    for contour in contours[:n_candidates]:
        contour_area = cv2.contourArea(contour)
        if not 0.08 * area <= contour_area <= 0.90 * area:
            continue
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        box_points = cv2.boxPoints(cv2.minAreaRect(hull))
        box_area = cv2.contourArea(box_points)
        if box_area > 0 and hull_area / box_area > min_hull_fill_ratio:
            peri = cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, approx_epsilon * peri, True)
            points = approx.reshape(-1, 2) if len(approx) == 4 else box_points
            corners = order_corners(points)
            if corners is not None:
                break
    return {"success": corners is not None, "corners": corners,
            "preview": contour_preview(image, corners, contours),
            "extracted_preview": extracted_preview(image, corners),
            "intermediates": {"mask": mask}}


def otsu_threshold(image_path, n_candidates=5):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    corners = None
    area = image.shape[0] * image.shape[1]
    for contour in contours[:n_candidates]:
        contour_area = cv2.contourArea(contour)
        if not 0.05 * area <= contour_area <= 0.95 * area:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4:
            corners = order_corners(approx.reshape(-1, 2))
            break
    return {"success": corners is not None, "corners": corners,
            "preview": contour_preview(image, corners, contours),
            "extracted_preview": extracted_preview(image, corners),
            "intermediates": {"threshold": thresh, "closed": closed}}


def canny_edges(image_path, n_candidates=5, canny_low=50, canny_high=100):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, canny_low, canny_high)
    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:n_candidates]
    corners = None
    for contour in contours:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.05 * peri, True)
        if len(approx) == 4:
            corners = order_corners(approx.reshape(-1, 2))
            break
    return {"success": corners is not None, "corners": corners,
            "preview": contour_preview(image, corners, contours),
            "extracted_preview": extracted_preview(image, corners),
            "intermediates": {"edged": edged}}
