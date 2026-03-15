import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

pytestmark = pytest.mark.integration


def test_data_processing_pipeline_smoke() -> None:
    if os.getenv("RUN_INTEGRATION_SMOKE") != "1":
        pytest.skip("Set RUN_INTEGRATION_SMOKE=1 to execute integration smoke checks.")

    load_dotenv()

    if not os.getenv("DATABASE_URL"):
        pytest.skip("DATABASE_URL is required for integration smoke checks.")

    from cvs_detection.data_processing.get_images_from_source import get_images_from_source
    from cvs_detection.data_processing.resize_and_normalize import resize_and_normalize

    get_images_from_source("equipment")
    resize_and_normalize(target_size=(224, 224), input_dir="data/", output_dir="data/processed/")

    processed_dir = Path("data/processed")
    assert processed_dir.exists()
    assert any(processed_dir.rglob("*.pt")), "Expected processed .pt files to be generated."
