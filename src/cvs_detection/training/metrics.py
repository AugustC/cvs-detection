from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch


def _prepare_binary_inputs(
    predictions: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if labels.ndim > 1:
        if labels.size(-1) > 1:
            labels = torch.argmax(labels, dim=-1)
        else:
            labels = labels.squeeze(-1)

    labels = labels.long()

    if predictions.ndim > 1:
        if predictions.size(-1) > 1:
            predictions = torch.argmax(predictions, dim=-1)
        else:
            predictions = predictions.squeeze(-1)

    if predictions.is_floating_point():
        pred_min = float(predictions.min().item())
        pred_max = float(predictions.max().item())
        if pred_min < 0.0 or pred_max > 1.0:
            predictions = torch.sigmoid(predictions)
        predictions = (predictions >= 0.5).long()
    else:
        predictions = predictions.long()

    return predictions.view(-1), labels.view(-1)


@dataclass
class Metric(ABC):
    name: str
    value: float = 0.0
    context: dict = field(default_factory=dict)

    @abstractmethod
    def calculate(self, predictions: torch.Tensor, labels: torch.Tensor) -> float:
        raise NotImplementedError("Subclasses must implement calculate method")


class Accuracy(Metric):
    def __init__(self, context: dict | None = None):
        super().__init__(name="accuracy", context=context or {})

    def calculate(self, predictions: torch.Tensor, labels: torch.Tensor) -> float:
        preds, targets = _prepare_binary_inputs(predictions, labels)
        self.value = float((preds == targets).float().mean().item())
        return self.value


class Precision(Metric):
    def __init__(self, context: dict | None = None):
        super().__init__(name="precision", context=context or {})

    def calculate(self, predictions: torch.Tensor, labels: torch.Tensor) -> float:
        preds, targets = _prepare_binary_inputs(predictions, labels)
        true_positive = ((preds == 1) & (targets == 1)).sum().float()
        predicted_positive = (preds == 1).sum().float()
        self.value = float((true_positive / (predicted_positive + 1e-12)).item())
        return self.value


class Recall(Metric):
    def __init__(self, context: dict | None = None):
        super().__init__(name="recall", context=context or {})

    def calculate(self, predictions: torch.Tensor, labels: torch.Tensor) -> float:
        preds, targets = _prepare_binary_inputs(predictions, labels)
        true_positive = ((preds == 1) & (targets == 1)).sum().float()
        actual_positive = (targets == 1).sum().float()
        self.value = float((true_positive / (actual_positive + 1e-12)).item())
        return self.value


class F1(Metric):
    def __init__(self, context: dict | None = None):
        super().__init__(name="f1", context=context or {})

    def calculate(self, predictions: torch.Tensor, labels: torch.Tensor) -> float:
        preds, targets = _prepare_binary_inputs(predictions, labels)
        true_positive = ((preds == 1) & (targets == 1)).sum().float()
        predicted_positive = (preds == 1).sum().float()
        actual_positive = (targets == 1).sum().float()

        precision = true_positive / (predicted_positive + 1e-12)
        recall = true_positive / (actual_positive + 1e-12)
        self.value = float((2 * precision * recall / (precision + recall + 1e-12)).item())
        return self.value
