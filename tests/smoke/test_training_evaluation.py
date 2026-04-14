from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from cvs_detection.data_processing import DatasetLoader
from cvs_detection.pipelines.train_evaluate import TrainEvaluatePipeline


@pytest.fixture
def temp_ml_train_dir(tmp_path: Path) -> Path:
    root = tmp_path / "ml_train"
    for mode in ("train", "val"):
        for class_name in ("no_cvs", "cvs"):
            class_dir = root / mode / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for i in range(3):
                patient_id = f"{class_name}_patient_{i}"
                torch.save(
                    torch.randn((3, 224, 224), dtype=torch.float32),
                    class_dir / f"{patient_id}_frame_{i}.pt",
                )
    return root


@pytest.fixture
def simple_model() -> nn.Module:
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 224 * 224, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    )
    model.name = "test_model"
    return model


def make_cfg(
    data_root: Path,
    *,
    epochs: int = 1,
    batch_size: int = 2,
    learning_rate: float = 1e-3,
) -> OmegaConf:
    return OmegaConf.create(
        {
            "model": {"name": "resnet50", "pretrained": False},
            "training": {"epochs": epochs, "batch_size": batch_size},
            "optimizer": {"learning_rate": learning_rate},
            "dataset": {"root": str(data_root)},
            "experiment": {
                "name": "test_exp",
                "metrics": ["accuracy"],
                "monitor_metric": "accuracy",
            },
        }
    )


class TestRunEpoch:
    def test_training_epoch(self, simple_model: nn.Module, temp_ml_train_dir: Path) -> None:
        cfg = make_cfg(temp_ml_train_dir)
        with patch("cvs_detection.pipelines.train_evaluate.build_model", return_value=simple_model):
            pipeline = TrainEvaluatePipeline(cfg=cfg)

        dataset = DatasetLoader(root_dir=temp_ml_train_dir, mode="train")
        dataloader = DataLoader(dataset, batch_size=2)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(pipeline.model.parameters(), lr=1e-3)

        loss, predictions, labels, sampled_images_by_patient = pipeline._run_epoch(
            dataloader=dataloader,
            criterion=criterion,
            optimizer=optimizer,
        )

        assert isinstance(loss, float)
        assert loss >= 0.0
        assert isinstance(predictions, torch.Tensor)
        assert isinstance(labels, torch.Tensor)
        assert predictions.shape == labels.shape
        assert predictions.numel() > 0
        assert sampled_images_by_patient == {}

    def test_validation_epoch(self, simple_model: nn.Module, temp_ml_train_dir: Path) -> None:
        cfg = make_cfg(temp_ml_train_dir)
        with patch("cvs_detection.pipelines.train_evaluate.build_model", return_value=simple_model):
            pipeline = TrainEvaluatePipeline(cfg=cfg)

        dataset = DatasetLoader(root_dir=temp_ml_train_dir, mode="val")
        dataloader = DataLoader(dataset, batch_size=2)
        criterion = nn.CrossEntropyLoss()
        loss, predictions, labels, sampled_images_by_patient = pipeline._run_epoch(
            dataloader=dataloader,
            criterion=criterion,
        )

        assert isinstance(loss, float)
        assert loss >= 0.0
        assert isinstance(predictions, torch.Tensor)
        assert isinstance(labels, torch.Tensor)
        assert predictions.shape == labels.shape
        assert predictions.numel() > 0
        assert len(sampled_images_by_patient) == len(dataset)


class TestTrainEvaluatePipeline:
    def test_run_completes_and_saves_checkpoint(
        self, simple_model: nn.Module, temp_ml_train_dir: Path
    ) -> None:
        cfg = make_cfg(temp_ml_train_dir, epochs=2)
        with (
            patch("cvs_detection.pipelines.train_evaluate.build_model", return_value=simple_model),
            patch("cvs_detection.training.experiment_manager.Run") as mock_run_class,
        ):
            mock_run = MagicMock()
            mock_run_class.return_value = mock_run
            pipeline = TrainEvaluatePipeline(cfg=cfg)
            pipeline.run(cfg=cfg)

        checkpoint_path = Path("models") / cfg.model.name / cfg.experiment.name / "best_model.pt"
        assert checkpoint_path.exists()
        mock_run_class.assert_called_once()
        mock_run.close.assert_called_once()

    def test_run_without_aim_tracking(
        self, simple_model: nn.Module, temp_ml_train_dir: Path
    ) -> None:
        cfg = make_cfg(temp_ml_train_dir, epochs=1)
        with (
            patch("cvs_detection.pipelines.train_evaluate.build_model", return_value=simple_model),
            patch("cvs_detection.training.experiment_manager.Run") as mock_run_class,
        ):
            pipeline = TrainEvaluatePipeline(cfg=cfg)
            pipeline.run(cfg=cfg)

        mock_run_class.assert_called_once()

    @pytest.mark.parametrize(
        ("epochs", "batch_size", "learning_rate", "error_pattern"),
        [
            (0, 2, 1e-3, "epochs must be >= 1"),
            (1, 0, 1e-3, "batch_size must be >= 1"),
            (1, 2, 0.0, "learning_rate must be > 0"),
        ],
    )
    def test_invalid_params_raise(
        self,
        simple_model: nn.Module,
        temp_ml_train_dir: Path,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        error_pattern: str,
    ) -> None:
        cfg = make_cfg(
            temp_ml_train_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )
        with patch("cvs_detection.pipelines.train_evaluate.build_model", return_value=simple_model):
            pipeline = TrainEvaluatePipeline(cfg=cfg)
            with pytest.raises(ValueError, match=error_pattern):
                pipeline.run(cfg=cfg)
