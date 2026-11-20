from cvs_detection.training.metrics import Accuracy, F1, Metric, Precision, Recall


def build_metrics(metric_names: list[str]) -> list[Metric]:
    """Build a list of metric instances by their names.

    Args:
        metric_names: List of metric names to build (case-insensitive).
                      Supported metrics: ['accuracy', 'precision', 'recall', 'f1']

    Returns:
        List of Metric instances.

    Raises:
        ValueError: If any metric name is not supported.
    """
    metrics = []
    for name in metric_names:
        name_lower = name.lower()
        if name_lower == "accuracy":
            metrics.append(Accuracy())
        elif name_lower == "precision":
            metrics.append(Precision())
        elif name_lower == "recall":
            metrics.append(Recall())
        elif name_lower == "f1":
            metrics.append(F1())
        else:
            raise ValueError(
                f"Unsupported metric '{name}'. "
                f"Supported metrics: ['accuracy', 'precision', 'recall', 'f1']."
            )
    return metrics
