from torch import nn

from cvs_detection.classification.models.vgg16 import VGG16Model
from cvs_detection.classification.models.resnet50 import ResNet50Model
from cvs_detection.classification.models.resnext50 import ResNeXt50Model
from cvs_detection.classification.models.resnest50 import ResNeSt50Model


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


