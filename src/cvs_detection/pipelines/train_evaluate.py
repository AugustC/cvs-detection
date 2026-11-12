from pathlib import Path

import torch
from omegaconf import OmegaConf
from logger import logger
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold

from cvs_detection.data_processing.dataset_loader import DatasetLoader, PatientLoader
from cvs_detection.training.experiment_manager import ExperimentManager
from cvs_detection.utils import build_model

def check_config(cfg: OmegaConf) -> None:
    if cfg.training.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {cfg.training.epochs}")
    if cfg.training.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {cfg.training.batch_size}")
    if cfg.optimizer.learning_rate <= 0:
        raise ValueError(
            f"learning_rate must be > 0, got {cfg.optimizer.learning_rate}"
        )

class TrainEvaluatePipeline:
    def __init__(
        self,
        cfg : OmegaConf,
    ) -> None:
        self.model = build_model(model_name=cfg.model.name, pretrained=cfg.model.pretrained)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

    def _run_epoch(
        self,
        dataloader: DataLoader[tuple[torch.Tensor, int, str]],
        criterion: nn.Module,
        batch_size: int,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> tuple[float, torch.Tensor, torch.Tensor, dict[str, tuple[torch.Tensor, int, int, str]]]:
        is_training = optimizer is not None
        if is_training:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        total_samples = 0
        all_predictions: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []
        sampled_images_by_patient: dict[str, tuple[torch.Tensor, int, int, str]] = {}

        for inputs, labels, sample_paths in dataloader:
            if inputs.size(0) < batch_size:
                continue
            inputs = inputs.to(self.device)
            labels_tensor = torch.as_tensor(
                labels, dtype=torch.long, device=self.device
            )

            if is_training:
                optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(is_training):
                outputs = self.model(inputs)
                loss = criterion(outputs, labels_tensor)

                if is_training:
                    loss.backward()
                    optimizer.step()

            predictions = outputs.argmax(dim=1)
            batch_size = labels_tensor.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            all_predictions.append(predictions.detach().cpu())
            all_labels.append(labels_tensor.detach().cpu())
            if not is_training:
                for i, sample_path in enumerate(sample_paths):
                    patient_id = self._extract_patient_id(sample_path)
                    if patient_id in sampled_images_by_patient:
                        continue
                    sampled_images_by_patient[patient_id] = (
                        inputs[i].detach().cpu(),
                        int(labels_tensor[i].item()),
                        int(predictions[i].item()),
                        sample_path,
                    )

        if total_samples == 0:
            raise ValueError("Dataset is empty. Cannot run training/evaluation epoch.")

        avg_loss = total_loss / total_samples
        return (
            avg_loss,
            torch.cat(all_predictions),
            torch.cat(all_labels),
            sampled_images_by_patient,
        )

    @staticmethod
    def _extract_patient_id(sample_path: str) -> str:
        sample_name = Path(sample_path).stem
        patient_id, separator, _ = sample_name.partition("_frame_")
        if not separator:
            raise ValueError(
                f"Sample filename '{sample_name}' does not match expected format "
                "'<patient_id>_frame_<index>.pt'."
            )
        return patient_id

    def run(
        self,
        cfg: OmegaConf,
    ) -> float:
        check_config(cfg)

        input_dir = Path(cfg.dataset.root) / "train"
        patients_loader = PatientLoader(root_dir=input_dir)
        patients = patients_loader.patients
        kfold = KFold(n_splits=cfg.training.kfold, shuffle=True, random_state=42)

        with ExperimentManager(cfg) as exp_manager:
            for i, (train_patients, val_patients) in enumerate(kfold.split(patients)):
                logger.info(
                    f"Split {i + 1}: {len(train_patients)} train patients, {len(val_patients)} val patients"
                )
                logger.info("Getting train dataset...")
                train_dataset = DatasetLoader(root_dir=cfg.dataset.root,
                                              sample_idx = [patients[idx] for idx in train_patients],
                                              mode="train",
                                              transform_operations=cfg.transformations if "transformations" in cfg else {})
                logger.info("Getting val dataset...")
                val_dataset = DatasetLoader(root_dir=cfg.dataset.root,
                                            sample_idx = [patients[idx] for idx in val_patients],
                                            mode="train",
                                            transform_operations=cfg.transformations if "transformations" in cfg else {})
                logger.info(f"Train patients: {sorted([patients[idx] for idx in train_patients])}")

                logger.info(f"Val patients: {sorted([patients[idx] for idx in val_patients])}")
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=cfg.training.batch_size,
                    shuffle=True,
                    num_workers=0,
                )
                val_loader = DataLoader(
                    val_dataset,
                    batch_size=cfg.training.batch_size,
                    shuffle=False,
                    num_workers=0,
                )

                criterion = nn.CrossEntropyLoss()
                optimizer = torch.optim.Adam(
                    self.model.parameters(), lr=cfg.optimizer.learning_rate
                )

                logger.info(
                    "Starting training for %s epochs on device=%s",
                    cfg.training.epochs,
                    self.device,
                )
                for epoch in range(1, cfg.training.epochs + 1):
                    train_loss, train_predictions, train_labels, _ = self._run_epoch(
                        dataloader=train_loader,
                        criterion=criterion,
                        batch_size=cfg.training.batch_size,
                        optimizer=optimizer,
                    )
                    with torch.no_grad():
                        (
                            val_loss,
                            val_predictions,
                            val_labels,
                            val_sampled_images_by_patient,
                        ) = self._run_epoch(
                            dataloader=val_loader,
                            criterion=criterion,
                            batch_size=cfg.training.batch_size,
                        )

                    logger.info(
                        f"- {exp_manager.experiment_name} - Epoch {epoch}/{cfg.training.epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}",
                    )

                    exp_manager.record_epoch(
                        epoch=epoch,
                        fold=i,
                        train_loss=train_loss,
                        val_loss=val_loss,
                        train_predictions=train_predictions,
                        train_labels=train_labels,
                        val_predictions=val_predictions,
                        val_labels=val_labels,
                        val_sampled_images_by_patient=val_sampled_images_by_patient,
                        model=self.model,
                        optimizer=optimizer,
                    )
                exp_manager.record_split()

            logger.info(
                "Training completed for experiment '%s'", exp_manager.experiment_name
            )
        return exp_manager.best_metric_value
