from torch import nn

from cvs_detection.models.vgg16 import VGG16Model
from cvs_detection.models.resnet50 import ResNet50Model
from cvs_detection.models.resnext50 import ResNeXt50Model


def build_model(model_name: str, num_classes: int, pretrained: bool) -> nn.Module:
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
        return VGG16Model(num_classes=num_classes, pretrained=pretrained)
    elif model_name_lower == "resnet50":
        return ResNet50Model(num_classes=num_classes, pretrained=pretrained)
    elif model_name_lower == "resnext50":
        return ResNeXt50Model(num_classes=num_classes, pretrained=pretrained)

    raise ValueError(
        f"Unsupported model '{model_name}'. "
        f"Supported models: ['vgg16', 'resnet50', 'resnext50']."
    )
