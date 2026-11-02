from torch import nn

from cvs_detection.models.vgg16 import VGG16Model
from cvs_detection.models.resnet50 import ResNet50Model
from cvs_detection.models.resnext50 import ResNeXt50Model
from cvs_detection.models.resnest50 import ResNeSt50Model
from cvs_detection.training.metrics import Accuracy, F1, Metric, Precision, Recall


def build_model(model_name: str, pretrained: bool) -> nn.Module:
    """Build a model instance by name.

    Args:
        model_name: Name of the model to build (case-insensitive).
                    Supported models: ['vgg16', 'resnet50', 'resnext50']
        num_classes: Number of output classes for the model.
        pretrained: Whether to load pretrained weights.

    Returns:
        Model instance.

    Raises:
        ValueError: If the model name is not supported.
    """
    model_name_lower = model_name.lower()

    if model_name_lower == "vgg16":
        model = VGG16Model(pretrained=pretrained)
    elif model_name_lower == "resnet50":
        model = ResNet50Model(pretrained=pretrained)
    elif model_name_lower == "resnext50":
        model = ResNeXt50Model(pretrained=pretrained)
    elif model_name_lower == "resnest50":
        model = ResNeSt50Model(pretrained=pretrained)
    else:
        raise ValueError(
            f"Unsupported model '{model_name}'. "
            f"Supported models: ['vgg16', 'resnet50', 'resnext50', 'resnest50']."
        )

    # TODO: Add condition if multiple GPUs
    return nn.DataParallel(model)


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
