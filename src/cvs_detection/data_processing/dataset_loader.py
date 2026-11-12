from pathlib import Path
import os

import torch
from torch import Tensor
from torch.utils.data import Dataset
from .utils import get_random_transform

from logger import logger

class PatientLoader:

    def __init__(self,
                 root_dir: str | Path = "data/ml_train/train") -> None:
        self.root_dir = Path(root_dir)
        classes = [d for d in os.listdir(self.root_dir) if os.path.isdir(self.root_dir / d)]

        self.patients = []
        for c in classes:
            # TODO: search for subdir too, to avoid train+
            images = list((self.root_dir / c).glob("*"))
            self.patients += list({str(x.stem).split("_")[1] for x in images})
            logger.info(f"Found {len(images)} images in class '{c}'")
        logger.info(f"Found {len(self.patients)} patients in {self.root_dir}")



class DatasetLoader(Dataset[tuple[Tensor, int, str]]):
    VALID_MODES = ("train", "val", "test", "all")
    CLASS_TO_INDEX = {"no_cvs": 0, "cvs": 1}

    def __init__(
        self,
        root_dir: str | Path = "data/ml_train",
        sample_idx: list[str] | None = None,
        mode: str = "train",
        transform_operations: dict = {}
    ) -> None:
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.transform_operations = transform_operations

        if self.mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid mode '{self.mode}'. Expected one of {self.VALID_MODES}."
            )

        if self.mode == "all":
            self.mode_dir = self.root_dir
        else:
            self.mode_dir = self.root_dir / self.mode
        if not self.mode_dir.is_dir():
            raise FileNotFoundError(
                f"Split directory not found: '{self.mode_dir}'."
            )

        images = {}
        self.samples: list[tuple[Path, int]] = []
        for class_name, class_index in self.CLASS_TO_INDEX.items():
            #TODO: Should have a better way to do this.
            if sample_idx is not None:
                images[class_index] = [
                    file_path
                    for file_path in sorted(self.mode_dir.glob(f"**/{class_name}/*.pt"))
                    if any(idx in file_path.name for idx in sample_idx) if sample_idx is not None
                ]
                logger.info(f"Found {len(images[class_index])} samples for mode '{self.mode}' with sample_idx filter and class {class_name}.")
            else:
                images[class_index] = []
                for file_path in sorted(self.mode_dir.glob(f"**/{class_name}/*.pt")):
                    images[class_index] += file_path

        replicated_images = []
        if len(images[0]) < len(images[1]):
            small_class = 0
            big_class = 1
        else:
            small_class = 1
            big_class = 0

        logger.info(f"Class {small_class} has {len(images[small_class])} samples, class {big_class} has {len(images[big_class])} samples. Replicating class {small_class} to match class {big_class}.")
        replicated_images = (images[small_class] * ((len(images[big_class]) // len(images[small_class])) + 1))[:len(images[big_class])]
        images[small_class] = replicated_images

        self.samples = [(path, small_class) for path in images[small_class]] + [(path, big_class) for path in images[big_class]]
        if len(self.samples) == 0:
            raise ValueError(f"No samples found in '{self.mode_dir}'.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        sample_path, label = self.samples[index]
        tensor = torch.load(sample_path, map_location="cpu")

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"Loaded object at '{sample_path}' is not a torch.Tensor."
            )

        if self.transform_operations:
            transformation = get_random_transform(self.transform_operations)
            tensor = transformation(tensor)

        return tensor, label, str(sample_path)

