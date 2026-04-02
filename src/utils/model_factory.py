from torch import nn

from src.cvs_detection.models.vgg16 import VGG16Model


def build_model(model_name: str, num_classes: int, pretrained: bool) -> nn.Module:
    """Build a model instance by name.
    
    Args:
        model_name: Name of the model to build (case-insensitive).
                    Supported models: ['vgg16']
        num_classes: Number of output classes for the model.
        pretrained: Whether to load pretrained weights.
        
    Returns:
        Model instance.
        
    Raises:
        ValueError: If the model name is not supported.
    """
    if model_name.lower() == "vgg16":
        return VGG16Model(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported model '{model_name}'. Supported models: ['vgg16'].")
