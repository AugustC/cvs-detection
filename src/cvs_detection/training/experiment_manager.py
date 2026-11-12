from pathlib import Path
from omegaconf import OmegaConf
from aim import Run, Image
from logger import logger
from cvs_detection.utils import build_metrics
import torch


class ExperimentManager:
    def __init__(self, cfg: OmegaConf) -> None:
        self.experiment_name = f"{cfg.experiment.get(
            "name",
            f"exp_bs{cfg.training.batch_size}_lr{cfg.optimizer.learning_rate}_ep{cfg.training.epochs}_m{cfg.model.name}"
        )}{"_augmented" if cfg.transformations else ""}"
        self.experiment_dir = Path("models") / cfg.model.name / self.experiment_name
        self.cfg = cfg

        self.checkpoints_dir = self.experiment_dir / "checkpoints"
        self.best_checkpoint_path = self.experiment_dir / "best_model.pt"

        self.best_epoch = []
        self.best_metric_value = []
        self.best_epoch_split = -1
        self.best_metric_value_split = float("-inf")

        self.metrics = build_metrics(cfg.experiment.metrics)

    def record_split(self):
        self.best_epoch.append(self.best_epoch_split)
        self.best_metric_value.append(self.best_metric_value_split)
        self.best_epoch_split = -1
        self.best_metric_value_split = float("-inf")

    def __enter__(self):
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.run = Run(
            repo=".",
            experiment=self.experiment_name,
        )
        self.run.add_tag(self.cfg.model.name)
        self.run["hparams"] = {
            "epochs": self.cfg.training.epochs,
            #"model": self.cfg.model.name,
            "batch_size": self.cfg.training.batch_size,
            "learning_rate": self.cfg.optimizer.learning_rate,
            "data_root": str(self.cfg.dataset.root),
            "experiment_name": self.experiment_name,
            "experiment_dir": str(self.experiment_dir),
        }
        logger.info(
            "Experiment '%s' initialized with config: %s",
            self.experiment_name,
            self.cfg,
        )
        return self

    def _track_metrics(
        self,
        epoch: int,
        fold: int,
        train_predictions: torch.Tensor,
        train_labels: torch.Tensor,
        val_predictions: torch.Tensor,
        val_labels: torch.Tensor,
    ) -> dict[str, dict[str, float]]:
        split_data = (
            ("train", train_predictions, train_labels),
            ("val", val_predictions, val_labels),
        )
        metrics_by_split: dict[str, dict[str, float]] = {}
        for split, predictions, labels in split_data:
            split_metrics: dict[str, float] = {}
            for metric in self.metrics:
                metric.calculate(predictions, labels)
                metric_value = float(metric.value)
                split_metrics[metric.name] = metric_value
                self.run.track(
                    metric_value,
                    name=metric.name,
                    epoch=epoch,
                    context={"split": split, "fold" : fold},
                )
            metrics_by_split[split] = split_metrics
        return metrics_by_split

    def record_epoch(
        self,
        epoch: int,
        fold: int,
        train_loss: float,
        val_loss: float,
        train_predictions: torch.Tensor,
        train_labels: torch.Tensor,
        val_predictions: torch.Tensor,
        val_labels: torch.Tensor,
        val_sampled_images_by_patient: dict[str, tuple[torch.Tensor, int, int, str]],
        model,
        optimizer,
    ) -> None:
        self.run.track(train_loss, name="loss", epoch=epoch, context={"split": "train", "fold" : fold})
        self.run.track(val_loss, name="loss", epoch=epoch, context={"split": "val", "fold" : fold})
        metrics_by_split = self._track_metrics(
            epoch=epoch,
            fold=fold,
            train_predictions=train_predictions,
            train_labels=train_labels,
            val_predictions=val_predictions,
            val_labels=val_labels,
        )
        for patient_id, (image_tensor, label, prediction, sample_path) in sorted(
            val_sampled_images_by_patient.items()
        ):
            # TODO: Change the hardcoded replace paths and extensions
            aim_img = Image(sample_path.replace("ml_train/train", "raw").replace(".pt", ".png"), caption=f"pred_{prediction}-gt_{label}",format='jpeg', optimize=True, quality=50)
            self.run.track(
                aim_img,
                name="sampled_images",
                epoch=epoch,
                context={
                    "split": "val",
                    "patient_id": patient_id,
                    "sample_path": sample_path,
                    "label": label,
                    "prediction": prediction,
                    "type": "raw",
                    "fold": fold
                },
            )
            self.run.track(
                Image(image_tensor),
                name="tensor_images",
                epoch=epoch,
                context={
                    "split": "val",
                    "patient_id": patient_id,
                    "sample_path": sample_path,
                    "label": label,
                    "prediction": prediction,
                    "type": "tensor",
                    "fold": fold
                },
            )
        self.save_checkpoint(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            train_loss=train_loss,
            val_loss=val_loss,
            metrics_by_split=metrics_by_split,
        )

    def save_checkpoint(
        self,
        epoch,
        model,
        optimizer,
        train_loss: float,
        val_loss: float,
        metrics_by_split: dict[str, dict[str, float]],
    ):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_name": self.cfg.model.name,
            "experiment_name": self.experiment_name,
            "batch_size": self.cfg.training.batch_size,
            "learning_rate": self.cfg.optimizer.learning_rate,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        for split, split_metrics in metrics_by_split.items():
            for metric_name, metric_value in split_metrics.items():
                checkpoint[f"{split}_{metric_name}"] = metric_value

        monitor_metric_name = self.cfg.experiment.monitor_metric
        val_metrics = metrics_by_split.get("val", {})
        if monitor_metric_name not in val_metrics:
            raise ValueError(
                f"Monitor metric '{monitor_metric_name}' not found in validation metrics."
            )

        monitor_metric_value = val_metrics[monitor_metric_name]
        checkpoint_path = (
            self.checkpoints_dir
            / f"epoch_{epoch:03d}_{monitor_metric_name}_{monitor_metric_value:.4f}.pt"
        )
        if monitor_metric_value > self.best_metric_value_split:
            self.best_metric_value_split = monitor_metric_value
            self.best_epoch_split = epoch
            torch.save(
                checkpoint,
                self.best_checkpoint_path,
            )
            logger.info(
                "New best checkpoint saved at %s with %s=%.4f",
                self.best_checkpoint_path,
                monitor_metric_name,
                monitor_metric_value,
            )
        torch.save(
            checkpoint,
            checkpoint_path,
        )
        logger.info("Checkpoint saved at %s", checkpoint_path)

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type:
            logger.error(
                "Experiment '%s' terminated with an exception: %s",
                self.experiment_name,
                exc_value,
            )
            logger.error("Traceback: %s", traceback)
        self.run["best_epoch"] = sum(self.best_epoch) / len(self.best_epoch) if self.best_epoch else None
        self.run[f"avg_best_val_{self.cfg.experiment.monitor_metric}"] = sum(self.best_metric_value) / len(self.best_metric_value) if self.best_metric_value else None
        self.run.close()
        logger.info("Aim tracking completed. View results with: aim up")
