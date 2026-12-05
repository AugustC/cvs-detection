import random
from pathlib import Path


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def discover_patients(data_root: Path):
    patients = []
    if not data_root.exists():
        return patients
    for patient_dir in sorted(data_root.glob("*/*")):
        if not patient_dir.is_dir():
            continue
        project_dir = patient_dir.parent
        images = sorted(
            path for path in patient_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if images:
            patients.append({
                "project_id": project_dir.name,
                "patient_id": patient_dir.name,
                "image_paths": images,
            })
    return patients


def select_representative_image(patient, rng=None):
    rng = rng or random
    return rng.choice(patient["image_paths"])
