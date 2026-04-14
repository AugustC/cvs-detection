from pathlib import Path

import pytest
import torch

from cvs_detection.data_processing import DatasetLoader


@pytest.fixture
def temp_ml_train_dir(tmp_path: Path) -> Path:
    root = tmp_path / "ml_train"
    for mode in ("train", "val", "test"):
        for class_name in ("no_cvs", "cvs"):
            class_dir = root / mode / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                torch.zeros((3, 224, 224), dtype=torch.float32),
                class_dir / f"{class_name}_patient_frame_0.pt",
            )
    return root


@pytest.mark.parametrize("mode", ["train", "val", "test"])
def test_pt_classification_dataset_reads_split(temp_ml_train_dir: Path, mode: str) -> None:
    dataset = DatasetLoader(root_dir=temp_ml_train_dir, mode=mode)
    assert len(dataset) == 2
    tensor, label, sample_path = dataset[0]
    assert isinstance(tensor, torch.Tensor)
    assert label in (0, 1)
    assert sample_path.endswith(".pt")
