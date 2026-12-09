from pathlib import Path
import os

import torch
from torch import Tensor
from torch.utils.data import Dataset
from .utils import get_random_transform

from logger import logger

class PatientLoader:

    def __init__(self,
                 root_dir: str | Path = "data/ml_dataset/") -> None:
        self.root_dir = Path(root_dir)

        images = list((self.root_dir).glob("**/**/*"))
        logger.info(f"Found {len(images)} images")

        self.patients = list({str(x.parent.name) for x in images if str(x.parent.name).isdigit()})
        logger.info(f"Found {len(self.patients)} patients in {self.root_dir}")



class DatasetLoader(Dataset[tuple[Tensor, int, str]]):
    VALID_MODES = ("train", "val", "test", "all")

    def __init__(
        self,
        root_dir: str | Path = "data/ml_dataset",
        sample_idx: list[str] | None = None,
        mode: str = "train",
        transform_operations: dict | None = None
    ) -> None:
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.sample_idx = sample_idx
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

        self.samples = self.load_dataset()

    def load_dataset(self) -> list[tuple[Path, int]] :
        return []

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        return ([], 0, '')

