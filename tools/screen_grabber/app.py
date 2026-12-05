import random
import cv2
import numpy as np
import streamlit as st
from PIL import Image

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
except ImportError:
    streamlit_image_coordinates = None

from annotation_store import JsonLinesAnnotationStore
from image_loader import discover_patients, select_representative_image
from screen_methods import (
    lab_pillarbox,
    lab_pillarbox_variant,
    hsv_bezel,
    otsu_threshold,
    canny_edges,
    extracted_preview,
)


APP_DIR = __file__ and __import__("pathlib").Path(__file__).resolve().parent
REPOSITORY_ROOT = APP_DIR.parents[1]
DATA_ROOT = REPOSITORY_ROOT / "s3_data"
store = JsonLinesAnnotationStore(
    APP_DIR / "approved_annotations.jsonl",
    APP_DIR / "skipped_patients.jsonl",
)


def full_image_corners(image):
    height, width = image.shape[:2]
    points = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ], dtype="int32")
    preview = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    cv2.polylines(preview, [points.reshape(-1, 1, 2)], True, (0, 255, 0), 3)
    return points, preview


def manual_preview(image, points):
    preview = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    for index, point in enumerate(points):
        cv2.circle(preview, tuple(point), 8, (255, 0, 0), -1)
        cv2.putText(preview, str(index + 1), (point[0] + 10, point[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
    if len(points) == 4:
        cv2.polylines(preview, [np.asarray(points, dtype="int32").reshape(-1, 1, 2)],
                       True, (0, 255, 0), 3)
    return preview


def scale_click_to_image(click, image):
    height, width = image.shape[:2]
    rendered_width = click.get("width", width)
    rendered_height = click.get("height", height)
    if rendered_width <= 0 or rendered_height <= 0:
        return [int(click["x"]), int(click["y"])]
    x = int(round(click["x"] * width / rendered_width))
    y = int(round(click["y"] * height / rendered_height))
    return [min(max(x, 0), width - 1), min(max(y, 0), height - 1)]


def record_for(patient, image_path, image, source, corners):
    height, width = image.shape[:2]
    return {
        "project_id": int(patient["project_id"]) if str(patient["project_id"]).isdigit()
        else patient["project_id"],
        "patient_id": patient["patient_id"],
        "image_path": str(image_path.relative_to(REPOSITORY_ROOT)),
        "frame_index": image_path.stem,
        "source": source,
        "image_width": int(width),
        "image_height": int(height),
        "corners": [
            {"x": int(point[0]), "y": int(point[1])}
            for point in corners
        ],
    }


def advance():
    st.session_state.pop("selected_patient", None)
    st.session_state.pop("representative_path", None)
    st.session_state.pop("manual_points", None)
    st.session_state.pop("method_result", None)
    st.session_state.pop("mode", None)


st.set_page_config(page_title="Screen Corner Annotator", layout="wide")
st.title("Screen Corner Annotator")

handled = store.handled_keys()
patients = [
    patient for patient in discover_patients(DATA_ROOT)
    if f"{patient['project_id']}/{patient['patient_id']}" not in handled
]

st.sidebar.metric("Remaining patients", len(patients))
st.sidebar.metric("Handled patients", len(handled))
random.seed(st.session_state.get("representative_seed", 1729))

if not patients:
    st.success("No unannotated patients remain.")
    st.stop()

if "selected_patient" not in st.session_state:
    selected = random.choice(patients)
    st.session_state.selected_patient = selected
patient = st.session_state.selected_patient

if "representative_path" not in st.session_state:
    st.session_state.representative_path = str(
        select_representative_image(patient, random.Random(st.session_state.get(
            "representative_seed", 1729
        )))
    )
image_path = __import__("pathlib").Path(st.session_state.representative_path)
if not image_path.exists():
    advance()
    st.rerun()

image = cv2.imread(str(image_path))
if image is None:
    st.error(f"Could not read {image_path}")
    st.stop()

st.caption(
    f"Project {patient['project_id']} / Patient {patient['patient_id']} / "
    f"{image_path.name}"
)

method_columns = st.columns(7)
method_buttons = [
    ("LAB Pillarbox", "lab_pillarbox"),
    ("LAB Variant", "lab_variant"),
    ("HSV Bezel", "hsv"),
    ("Otsu", "otsu"),
    ("Canny", "canny"),
]
for column, (label, mode) in zip(method_columns[:5], method_buttons):
    if column.button(label):
        st.session_state.mode = mode
        st.session_state.pop("manual_points", None)
        st.session_state.pop("method_result", None)
with method_columns[5]:
    if st.button("Manual"):
        st.session_state.mode = "manual"
        st.session_state.manual_points = []
        st.session_state.pop("method_result", None)
with method_columns[6]:
    if st.button("Full Image / No Screen"):
        st.session_state.mode = "full_image"
        st.session_state.pop("manual_points", None)
        st.session_state.pop("method_result", None)

mode = st.session_state.get("mode")
l_threshold = st.sidebar.slider("LAB threshold", 0, 255, 45)
n_candidates = st.sidebar.slider("Candidates", 1, 20, 5)
canny_low = st.sidebar.slider("Canny low", 0, 255, 50)
canny_high = st.sidebar.slider("Canny high", 0, 255, 100)
if mode in {"lab_pillarbox", "lab_variant"}:
    lab_aspect_ratio = st.sidebar.slider(
        "LAB pillar aspect ratio",
        1.0,
        10.0,
        1.6,
        step=0.1,
    )
    lab_area_range = st.sidebar.slider(
        "LAB contour area range",
        0.001,
        0.900,
        (0.015, 0.300),
        step=0.001,
    )
    lab_contour_fill_ratio = st.sidebar.slider(
        "LAB contour-to-box fill",
        0.10,
        1.00,
        0.45,
        step=0.01,
    )
else:
    lab_aspect_ratio = 1.6
    lab_area_range = (0.015, 0.300)
    lab_contour_fill_ratio = 0.45

if mode == "hsv":
    hsv_value_threshold = st.sidebar.slider("HSV white Value threshold", 0, 255, 10)
    hsv_saturation_threshold = st.sidebar.slider("HSV white Saturation threshold", 0, 255, 50)
    hsv_approx_epsilon = st.sidebar.slider(
        "HSV polygon approximation",
        0.005,
        0.500,
        0.020,
        step=0.005,
    )
    hsv_min_hull_fill_ratio = st.sidebar.slider(
        "HSV hull fill ratio",
        0.50,
        1.00,
        0.85,
        step=0.01,
    )
else:
    hsv_value_threshold = 10
    hsv_saturation_threshold = 50
    hsv_approx_epsilon = 0.020
    hsv_min_hull_fill_ratio = 0.85

approved_corners = None
source = None

if mode == "manual":
    st.subheader("Manual annotation")
    if "manual_points" not in st.session_state:
        st.session_state.manual_points = []
    displayed = manual_preview(image, st.session_state.manual_points)
    pil_image = Image.fromarray(displayed)
    if streamlit_image_coordinates is not None:
        _, original_width = image.shape[:2]
        display_width = min(original_width, 900)
        click = streamlit_image_coordinates(
            pil_image,
            width=display_width,
            key=f"manual_{image_path}",
        )
        if click:
            point = scale_click_to_image(click, image)
            if len(st.session_state.manual_points) < 4 and point not in st.session_state.manual_points:
                st.session_state.manual_points.append(point)
    else:
        st.image(pil_image, use_container_width=True)
        st.warning("Install streamlit-image-coordinates to enable image clicks.")
    st.write(f"Clicked points: {st.session_state.manual_points}")
    if st.button("Reset points"):
        st.session_state.manual_points = []
        st.rerun()
    if len(st.session_state.manual_points) == 4:
        approved_corners = np.asarray(st.session_state.manual_points, dtype="int32")
        source = "manual"

elif mode == "full_image":
    st.subheader("Full Image / No Screen")
    approved_corners, preview = full_image_corners(image)
    st.image(preview, use_container_width=True)
    source = "full_image"

elif mode in {"lab_pillarbox", "lab_variant", "hsv", "otsu", "canny"}:
    st.subheader("Automatic method preview")
    if st.button("Run method"):
        if mode == "lab_pillarbox":
            result = lab_pillarbox(image_path, l_threshold=l_threshold,
                                   n_candidates=n_candidates,
                                   aspect_ratio=lab_aspect_ratio,
                                   min_area_ratio=lab_area_range[0],
                                   max_area_ratio=lab_area_range[1],
                                   contour_fill_ratio=lab_contour_fill_ratio)
        elif mode == "lab_variant":
            result = lab_pillarbox_variant(image_path, l_threshold=l_threshold,
                                           n_candidates=n_candidates,
                                           aspect_ratio=lab_aspect_ratio,
                                           min_area_ratio=lab_area_range[0],
                                           max_area_ratio=lab_area_range[1],
                                           contour_fill_ratio=lab_contour_fill_ratio)
        elif mode == "hsv":
            result = hsv_bezel(
                image_path,
                n_candidates=n_candidates,
                approx_epsilon=hsv_approx_epsilon,
                min_hull_fill_ratio=hsv_min_hull_fill_ratio,
                value_threshold=hsv_value_threshold,
                saturation_threshold=hsv_saturation_threshold,
            )
        elif mode == "otsu":
            result = otsu_threshold(image_path, n_candidates=n_candidates)
        else:
            result = canny_edges(image_path, n_candidates=n_candidates,
                                 canny_low=canny_low, canny_high=canny_high)
        st.session_state.method_result = result
    result = st.session_state.get("method_result")
    if result:
        preview_columns = st.columns(2)
        preview_columns[0].caption("Detected contours")
        preview_columns[0].image(result["preview"], use_container_width=True)
        if result["success"]:
            approved_corners = result["corners"]
            source = mode
            extracted = result.get("extracted_preview")
            if extracted is None:
                extracted = extracted_preview(image, approved_corners)
            preview_columns[1].caption("Extracted screen")
            if extracted is not None:
                preview_columns[1].image(extracted, use_container_width=True)
            else:
                preview_columns[1].warning("Extracted preview unavailable.")
        else:
            st.warning("No valid four-corner result was found.")
else:
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)

st.divider()
action_columns = st.columns(3)
if action_columns[0].button("Approved", disabled=approved_corners is None):
    record = record_for(patient, image_path, image, source, approved_corners)
    if store.save_approved(record):
        st.success("Approved annotation saved.")
        advance()
        st.rerun()
    else:
        st.warning("This patient is already recorded.")

if action_columns[1].button("Skip"):
    record = {
        "project_id": int(patient["project_id"]) if str(patient["project_id"]).isdigit()
        else patient["project_id"],
        "patient_id": patient["patient_id"],
        "image_path": str(image_path.relative_to(REPOSITORY_ROOT)),
        "status": "skipped",
    }
    if store.save_skipped(record):
        advance()
        st.rerun()
