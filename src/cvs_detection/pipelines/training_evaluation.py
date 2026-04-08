import argparse
import json
from pathlib import Path
from typing import Any

import torch
from aim import Run
from logger import logger
from torch import nn
from torch.utils.data import DataLoader

from cvs_detection.data_processing.dataset_loader import DatasetLoader
from cvs_detection.utils import build_model, parse_bool


def _run_epoch(
    model: nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_training = optimizer is not None
    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels_tensor = torch.as_tensor(labels, dtype=torch.long, device=device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            outputs = model(inputs)
            loss = criterion(outputs, labels_tensor)

            if is_training:
                loss.backward()
                optimizer.step()

        predictions = outputs.argmax(dim=1)
        batch_size = labels_tensor.size(0)
        total_samples += batch_size
        total_correct += (predictions == labels_tensor).sum().item()
        total_loss += loss.item() * batch_size

    if total_samples == 0:
        raise ValueError("Dataset is empty. Cannot run training/evaluation epoch.")

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


def train_and_evaluate(
    model: nn.Module,
    data_root: str | Path = "data/ml_train",
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    num_workers: int = 0,
    device: str | None = None,
    experiment_name: str | None = None,
    track_with_aim: bool = True,
    model_name: str = "vgg16",
    save_all_checkpoints: bool = True,
) -> dict[str, Any]:
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be > 0, got {learning_rate}")

    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = model.to(resolved_device)

    # Build experiment-specific directory structure
    if experiment_name is None:
        experiment_name = f"exp_bs{batch_size}_lr{learning_rate}_ep{epochs}_m{model_name}"

    experiment_dir = Path("models") / model_name / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    # Override checkpoint_path to be experiment-specific
    checkpoint_path = experiment_dir / "best_model.pt"
    checkpoints_dir = experiment_dir / "checkpoints"
    if save_all_checkpoints:
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

    run = None
    if track_with_aim:
        run = Run(
            repo=".",
            experiment=experiment_name,
        )
        run["hparams"] = {
            "model": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "num_workers": num_workers,
            "device": str(resolved_device),
            "data_root": str(data_root),
            "checkpoint_path": str(checkpoint_path),
            "experiment_name": experiment_name,
            "experiment_dir": str(experiment_dir),
        }

    train_dataset = DatasetLoader(root_dir=data_root, mode="train")
    val_dataset = DatasetLoader(root_dir=data_root, mode="val")
    if len(train_dataset) == 0:
        raise ValueError("Train dataset is empty.")
    if len(val_dataset) == 0:
        raise ValueError("Validation dataset is empty.")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history: list[dict[str, float | int]] = []
    best_val_accuracy = float("-inf")
    best_epoch = -1

    logger.info("Starting training for %s epochs on device=%s", epochs, resolved_device)
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = _run_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            device=resolved_device,
            optimizer=optimizer,
        )
        with torch.no_grad():
            val_loss, val_accuracy = _run_epoch(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=resolved_device,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )
        logger.info(
            "Epoch %s/%s - train_loss=%.6f train_acc=%.4f val_loss=%.6f val_acc=%.4f",
            epoch,
            epochs,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
        )

        if run is not None:
            run.track(train_loss, name="loss", epoch=epoch, context={"subset": "train"})
            run.track(train_accuracy, name="accuracy", epoch=epoch, context={"subset": "train"})
            run.track(val_loss, name="loss", epoch=epoch, context={"subset": "val"})
            run.track(val_accuracy, name="accuracy", epoch=epoch, context={"subset": "val"})

        # Save checkpoint for this epoch if requested
        if save_all_checkpoints:
            epoch_checkpoint_path = checkpoints_dir / f"epoch_{epoch:03d}_valacc_{val_accuracy:.4f}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_accuracy,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                    "model_name": model_name,
                    "experiment_name": experiment_name,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                },
                epoch_checkpoint_path,
            )
        #
        # Save best model checkpoint
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_accuracy,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                    "model_name": model_name,
                    "experiment_name": experiment_name,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                },
                checkpoint_path,
            )
            logger.info(
                "Saved new best checkpoint at epoch=%s with val_accuracy=%.4f to %s",
                epoch,
                val_accuracy,
                checkpoint_path,
            )

    results = {
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "device": str(resolved_device),
        "model_name": model_name,
        "experiment_name": experiment_name,
        "checkpoint_path": str(checkpoint_path),
        "experiment_dir": str(experiment_dir),
        "history": history,
    }

    if run is not None:
        run["best_epoch"] = best_epoch
        run["best_val_accuracy"] = best_val_accuracy
        run.close()
        logger.info("Aim tracking completed. View results with: aim up")

    return results


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Train a model on train split and evaluate on val split."
    )
    parser.add_argument("--model", type=str, default="vgg16", help="Model name.")
    parser.add_argument("--pretrained", type=parse_bool, default=True)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--data_root", type=str, default="data/ml_train")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--track_with_aim", type=parse_bool, default=True)
    parser.add_argument("--save_all_checkpoints", type=parse_bool, default=True)
    args = parser.parse_args()

    model = build_model(
        model_name=args.model, num_classes=args.num_classes, pretrained=args.pretrained
    )
    train_and_evaluate(
        model=model,
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
        device=args.device,
        experiment_name=args.experiment_name,
        track_with_aim=args.track_with_aim,
        model_name=args.model,
        save_all_checkpoints=args.save_all_checkpoints,
    )


if __name__ == "__main__":
    main()
