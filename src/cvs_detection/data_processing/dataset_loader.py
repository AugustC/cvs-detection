from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset
from .utils import get_random_transform


class DatasetLoader(Dataset[tuple[Tensor, int, str]]):
    VALID_MODES = ("train", "val", "test")
    CLASS_TO_INDEX = {"no_cvs": 0, "cvs": 1}

    def __init__(
        self,
        root_dir: str | Path = "data/ml_train",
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

        self.mode_dir = self.root_dir / self.mode
        if not self.mode_dir.is_dir():
            raise FileNotFoundError(
                f"Split directory not found: '{self.mode_dir}'."
            )

        self.samples: list[tuple[Path, int]] = []
        for class_name, class_index in self.CLASS_TO_INDEX.items():
            class_dir = self.mode_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(
                    f"Class directory not found for mode '{self.mode}': '{class_dir}'."
                )

            for file_path in sorted(class_dir.glob("*.pt")):
                self.samples.append((file_path, class_index))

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

