import os
from typing import Callable
from torchvision import transforms
from torch import Tensor
import random


def output_setup(output_dir: str = 'data/processed'):
    """
        Create the necessary output directories for processed images.

        Parameters:
            output_dir (str): The base directory to save the processed images.
    """
    # Create output directories if they don't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if not os.path.exists(os.path.join(output_dir, 'cvs')):
        os.makedirs(os.path.join(output_dir, 'cvs'))
    if not os.path.exists(os.path.join(output_dir, 'no_cvs')):
        os.makedirs(os.path.join(output_dir, 'no_cvs'))


def get_random_transform(transform_operations : dict) -> Callable[[Tensor], Tensor]:
    """
    Get a random transform function based on the provided list of operations.

    Parameters:
        transform_operations (list[str] | None): List of transformation operation names.

    Returns:
        callable | None: A random transform function or None if no operations are provided.
    """
    if not transform_operations:
        raise ValueError("No transformation operations provided.")

    operation = random.choice(list(transform_operations))
    if operation == "rotation":
        transform = transforms.RandomRotation(degrees=transform_operations[operation])
    elif operation == "brightness":
        transform = transforms.ColorJitter(brightness=transform_operations[operation])
    elif operation == "contrast":
        transform = transforms.ColorJitter(contrast=transform_operations[operation])
    elif operation == "horizontal_flip":
        transform = transforms.RandomHorizontalFlip(p=transform_operations[operation])
    elif operation == "vertical_flip":
        transform = transforms.RandomVerticalFlip(p=transform_operations[operation])
    elif operation == "translation":
        transform = transforms.RandomAffine(degrees=0, translate=tuple(transform_operations[operation]))
    elif operation == "scale":
        transform = transforms.RandomAffine(degrees=0, scale=tuple(transform_operations[operation]))
    elif operation == "None":
        transform = transforms.Lambda(lambda x: x)
    else:
        raise ValueError(f"Unknown transformation operation: {operation}")

    return transform

