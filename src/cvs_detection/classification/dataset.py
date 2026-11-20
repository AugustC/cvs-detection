from cvs_detection.data_processing.dataset_loader import DatasetLoader
import torch
from torch import Tensor

from logger import logger

CVS_LABEL = 1
NO_CVS_LABEL = 0

class ClassificationDatasetLoader(DatasetLoader):
    CLASS_TO_INDEX = {"no_cvs": NO_CVS_LABEL, "cvs": CVS_LABEL}

    def __init__(self,
                 root_dir,
                 mode="train",
                 sample_idx=None,
                 transform_operations={}):
        super().__init__(root_dir=root_dir,
                         mode = mode,
                         sample_idx = sample_idx)


    def load_dataset(self):
        # Implement the logic to load the dataset from the specified path
        pass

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

