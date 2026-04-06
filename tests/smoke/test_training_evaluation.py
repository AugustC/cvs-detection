import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from cvs_detection.data_processing import DatasetLoader
from cvs_detection.pipelines.training_evaluation import _run_epoch, train_and_evaluate


@pytest.fixture
def temp_ml_train_dir(tmp_path: Path) -> Path:
    """Create a temporary directory with minimal train/val datasets."""
    root = tmp_path / "ml_train"
    for mode in ("train", "val"):
        for class_name in ("no_cvs", "cvs"):
            class_dir = root / mode / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            # Create a few samples per class
            for i in range(3):
                torch.save(
                    torch.randn((3, 224, 224), dtype=torch.float32),
                    class_dir / f"{class_name}_sample_{i}.pt",
                )
    return root


@pytest.fixture
def simple_model() -> nn.Module:
    """Create a simple test model."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 224 * 224, 128),
        nn.ReLU(),
        nn.Linear(128, 2),
    )


class TestRunEpoch:
    """Test _run_epoch function."""

    def test_training_epoch(self, simple_model: nn.Module, temp_ml_train_dir: Path) -> None:
        """Test that training epoch runs without errors."""
        dataset = DatasetLoader(root_dir=temp_ml_train_dir, mode="train")
        dataloader = DataLoader(dataset, batch_size=2)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(simple_model.parameters(), lr=1e-3)
        device = torch.device("cpu")

        loss, accuracy = _run_epoch(
            model=simple_model,
            dataloader=dataloader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )

        assert isinstance(loss, float)
        assert isinstance(accuracy, float)
        assert 0.0 <= accuracy <= 1.0
        assert loss >= 0.0

    def test_validation_epoch(self, simple_model: nn.Module, temp_ml_train_dir: Path) -> None:
        """Test that validation epoch runs without errors (no optimizer)."""
        dataset = DatasetLoader(root_dir=temp_ml_train_dir, mode="val")
        dataloader = DataLoader(dataset, batch_size=2)
        criterion = nn.CrossEntropyLoss()
        device = torch.device("cpu")

        loss, accuracy = _run_epoch(
            model=simple_model,
            dataloader=dataloader,
            criterion=criterion,
            device=device,
            optimizer=None,
        )

        assert isinstance(loss, float)
        assert isinstance(accuracy, float)
        assert 0.0 <= accuracy <= 1.0
        assert loss >= 0.0

    def test_empty_dataset_raises_error(self, simple_model: nn.Module) -> None:
        """Test that running epoch on empty dataset raises ValueError."""
        empty_dataloader = DataLoader([])
        criterion = nn.CrossEntropyLoss()
        device = torch.device("cpu")

        with pytest.raises(ValueError, match="Dataset is empty"):
            _run_epoch(
                model=simple_model,
                dataloader=empty_dataloader,
                criterion=criterion,
                device=device,
                optimizer=None,
            )


class TestTrainAndEvaluate:
    """Test train_and_evaluate function."""

    def test_basic_training_completes(
        self, simple_model: nn.Module, temp_ml_train_dir: Path, tmp_path: Path
    ) -> None:
        """Test that basic training completes and produces expected outputs."""
        checkpoint_path = tmp_path / "models" / "best_model.pt"
        metrics_path = tmp_path / "models" / "metrics.json"

        with patch("cvs_detection.pipelines.training_evaluation.Run") as mock_run_class:
            mock_run = MagicMock()
            mock_run_class.return_value = mock_run

            results = train_and_evaluate(
                model=simple_model,
                data_root=temp_ml_train_dir,
                epochs=2,
                batch_size=2,
                learning_rate=1e-3,
                num_workers=0,
                device="cpu",
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                experiment_name="test_exp",
                track_with_aim=True,
                model_name="test_model",
            )

        # Validate results structure
        assert "best_epoch" in results
        assert "best_val_accuracy" in results
        assert "epochs" in results
        assert "history" in results
        assert results["epochs"] == 2
        assert len(results["history"]) == 2
        assert 1 <= results["best_epoch"] <= 2
        assert 0.0 <= results["best_val_accuracy"] <= 1.0

        # Validate history structure
        for epoch_data in results["history"]:
            assert "epoch" in epoch_data
            assert "train_loss" in epoch_data
            assert "train_accuracy" in epoch_data
            assert "val_loss" in epoch_data
            assert "val_accuracy" in epoch_data

        # Check checkpoint was saved
        assert checkpoint_path.exists()
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        assert "epoch" in checkpoint
        assert "model_state_dict" in checkpoint
        assert "optimizer_state_dict" in checkpoint
        assert "val_accuracy" in checkpoint

        # Check metrics were saved
        assert metrics_path.exists()
        saved_metrics = json.loads(metrics_path.read_text())
        assert saved_metrics["epochs"] == 2
        assert len(saved_metrics["history"]) == 2

        # Check Aim tracking was called
        mock_run_class.assert_called_once()
        mock_run.close.assert_called_once()

    def test_training_without_aim_tracking(
        self, simple_model: nn.Module, temp_ml_train_dir: Path, tmp_path: Path
    ) -> None:
        """Test that training works without Aim tracking."""
        checkpoint_path = tmp_path / "models" / "best_model.pt"
        metrics_path = tmp_path / "models" / "metrics.json"

        with patch("cvs_detection.pipelines.training_evaluation.Run") as mock_run_class:
            results = train_and_evaluate(
                model=simple_model,
                data_root=temp_ml_train_dir,
                epochs=1,
                batch_size=2,
                learning_rate=1e-3,
                num_workers=0,
                device="cpu",
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                track_with_aim=False,
                model_name="test_model",
            )

        # Aim should not be initialized
        mock_run_class.assert_not_called()
        assert results["epochs"] == 1
        assert checkpoint_path.exists()
        assert metrics_path.exists()

    def test_validation_errors_for_invalid_params(
        self, simple_model: nn.Module, temp_ml_train_dir: Path, tmp_path: Path
    ) -> None:
        """Test that invalid parameters raise appropriate errors."""
        checkpoint_path = tmp_path / "models" / "best_model.pt"
        metrics_path = tmp_path / "models" / "metrics.json"

        # Test epochs < 1
        with pytest.raises(ValueError, match="epochs must be >= 1"):
            train_and_evaluate(
                model=simple_model,
                data_root=temp_ml_train_dir,
                epochs=0,
                batch_size=2,
                learning_rate=1e-3,
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                track_with_aim=False,
            )

        # Test batch_size < 1
        with pytest.raises(ValueError, match="batch_size must be >= 1"):
            train_and_evaluate(
                model=simple_model,
                data_root=temp_ml_train_dir,
                epochs=1,
                batch_size=0,
                learning_rate=1e-3,
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                track_with_aim=False,
            )

        # Test learning_rate <= 0
        with pytest.raises(ValueError, match="learning_rate must be > 0"):
            train_and_evaluate(
                model=simple_model,
                data_root=temp_ml_train_dir,
                epochs=1,
                batch_size=2,
                learning_rate=0.0,
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                track_with_aim=False,
            )

    def test_empty_train_dataset_raises_error(
        self, simple_model: nn.Module, tmp_path: Path
    ) -> None:
        """Test that empty train dataset raises ValueError or FileNotFoundError."""
        empty_root = tmp_path / "empty_ml_train"
        empty_root.mkdir()
        (empty_root / "train").mkdir()
        (empty_root / "val").mkdir()

        checkpoint_path = tmp_path / "models" / "best_model.pt"
        metrics_path = tmp_path / "models" / "metrics.json"

        with pytest.raises(
            (ValueError, FileNotFoundError),
            match="Train dataset is empty|Class directory not found for mode 'train'",
        ):
            train_and_evaluate(
                model=simple_model,
                data_root=empty_root,
                epochs=1,
                batch_size=2,
                learning_rate=1e-3,
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                track_with_aim=False,
            )

    def test_empty_val_dataset_raises_error(
        self, simple_model: nn.Module, tmp_path: Path
    ) -> None:
        """Test that empty validation dataset raises ValueError or FileNotFoundError."""
        root = tmp_path / "partial_ml_train"
        for class_name in ("no_cvs", "cvs"):
            train_dir = root / "train" / class_name
            train_dir.mkdir(parents=True, exist_ok=True)
        torch.save(torch.randn((3, 224, 224)), train_dir / "sample.pt")
        (root / "val").mkdir()

        checkpoint_path = tmp_path / "models" / "best_model.pt"
        metrics_path = tmp_path / "models" / "metrics.json"

        with pytest.raises(
            (ValueError, FileNotFoundError),
            match="Validation dataset is empty|Class directory not found for mode 'val'",
        ):
            train_and_evaluate(
                model=simple_model,
                data_root=root,
                epochs=1,
                batch_size=2,
                learning_rate=1e-3,
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                track_with_aim=False,
            )

    def test_device_selection(
        self, simple_model: nn.Module, temp_ml_train_dir: Path, tmp_path: Path
    ) -> None:
        """Test device selection logic."""
        checkpoint_path = tmp_path / "models" / "best_model.pt"
        metrics_path = tmp_path / "models" / "metrics.json"

        # Test explicit CPU device
        with patch("cvs_detection.pipelines.training_evaluation.Run"):
            results = train_and_evaluate(
                model=simple_model,
                data_root=temp_ml_train_dir,
                epochs=1,
                batch_size=2,
                learning_rate=1e-3,
                device="cpu",
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                track_with_aim=False,
            )
        assert results["device"] == "cpu"

        # Test None device (should auto-select)
        with patch("cvs_detection.pipelines.training_evaluation.Run"):
            results = train_and_evaluate(
                model=simple_model,
                data_root=temp_ml_train_dir,
                epochs=1,
                batch_size=2,
                learning_rate=1e-3,
                device=None,
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                track_with_aim=False,
            )
        assert results["device"] in ("cpu", "cuda")

    def test_checkpoint_saves_best_model_only(
        self, simple_model: nn.Module, temp_ml_train_dir: Path, tmp_path: Path
    ) -> None:
        """Test that checkpoint is updated only when validation accuracy improves."""
        checkpoint_path = tmp_path / "models" / "best_model.pt"
        metrics_path = tmp_path / "models" / "metrics.json"

        with patch("cvs_detection.pipelines.training_evaluation.Run"):
            results = train_and_evaluate(
                model=simple_model,
                data_root=temp_ml_train_dir,
                epochs=3,
                batch_size=2,
                learning_rate=1e-3,
                device="cpu",
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                track_with_aim=False,
            )

        # Load checkpoint and verify it's from the best epoch
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        assert checkpoint["epoch"] == results["best_epoch"]
        assert checkpoint["val_accuracy"] == results["best_val_accuracy"]
