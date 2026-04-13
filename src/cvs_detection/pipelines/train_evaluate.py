import torch
from omegaconf import OmegaConf
from logger import logger
from torch import nn
from torch.utils.data import DataLoader

from cvs_detection.data_processing.dataset_loader import DatasetLoader
from cvs_detection.training.experiment_manager import ExperimentManager
from cvs_detection.utils import build_model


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
        dataloader: DataLoader[tuple[torch.Tensor, int]],
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> tuple[float, torch.Tensor, torch.Tensor]:
        is_training = optimizer is not None
        if is_training:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        total_samples = 0
        all_predictions: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        for inputs, labels in dataloader:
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

        if total_samples == 0:
            raise ValueError("Dataset is empty. Cannot run training/evaluation epoch.")

        avg_loss = total_loss / total_samples
        return avg_loss, torch.cat(all_predictions), torch.cat(all_labels)

    def run(
        self,
        cfg: OmegaConf,
    ) -> None:
        if cfg.training.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {cfg.training.epochs}")
        if cfg.training.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {cfg.training.batch_size}")
        if cfg.optimizer.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be > 0, got {cfg.optimizer.learning_rate}"
            )

        with ExperimentManager(cfg) as exp_manager:
            train_dataset = DatasetLoader(root_dir=cfg.dataset.root, mode="train")
            val_dataset = DatasetLoader(root_dir=cfg.dataset.root, mode="val")
            if len(train_dataset) == 0:
                raise ValueError("Train dataset is empty.")
            if len(val_dataset) == 0:
                raise ValueError("Validation dataset is empty.")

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
                train_loss, train_predictions, train_labels = self._run_epoch(
                    dataloader=train_loader,
                    criterion=criterion,
                    optimizer=optimizer,
                )
                with torch.no_grad():
                    val_loss, val_predictions, val_labels = self._run_epoch(
                        dataloader=val_loader,
                        criterion=criterion,
                    )

                logger.info(
                    "Epoch %s/%s - Train Loss: %.4f, Val Loss: %.4f",
                    epoch,
                    cfg.training.epochs,
                    train_loss,
                    val_loss
                )

                exp_manager.record_epoch(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    train_predictions=train_predictions,
                    train_labels=train_labels,
                    val_predictions=val_predictions,
                    val_labels=val_labels,
                    model=self.model,
                    optimizer=optimizer,
                )

        logger.info(
            "Training completed for experiment '%s'", exp_manager.experiment_name
        )
