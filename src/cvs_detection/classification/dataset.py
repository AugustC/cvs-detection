import torch
from torch import Tensor
from torchvision.transforms import v2
from PIL import Image
from pathlib import Path
from logger import logger

from cvs_detection.data_processing.dataset_loader import DatasetLoader
from cvs_detection.data_processing.utils import get_random_transform

CVS_LABEL = 1
NO_CVS_LABEL = 0

class ClassificationDatasetLoader(DatasetLoader):
    CLASS_TO_INDEX = {"no_cvs": NO_CVS_LABEL, "cvs": CVS_LABEL}

    def __init__(self,
                 root_dir,
                 mode="all",
                 sample_idx=None,
                 transform_operations={}):
        super().__init__(root_dir=root_dir,
                         mode = mode,
                         sample_idx = sample_idx)

    def replicate_images(self, images: dict[int, list[Path]]) -> dict[int, list[Path]]:
        replicated_images = []
        if len(images[CVS_LABEL]) < len(images[NO_CVS_LABEL]):
            small_class = CVS_LABEL
            big_class = NO_CVS_LABEL
        else:
            small_class = NO_CVS_LABEL
            big_class = CVS_LABEL

        logger.info(f"Class {small_class} has {len(images[small_class])} samples, class {big_class} has {len(images[big_class])} samples. Replicating class {small_class} to match class {big_class}.")
        replicated_images = (images[small_class] * ((len(images[big_class]) // len(images[small_class])) + 1))[:len(images[big_class])]
        images[small_class] = replicated_images
        return images


    def load_dataset(self):
        images_per_class: dict[int, list[Path]] = {}
        samples: list[tuple[Path, int]] = []
        for class_name, class_index in self.CLASS_TO_INDEX.items():
            if self.sample_idx is not None:
                images_per_class[class_index] = [
                    file_path
                    for patient_id in self.sample_idx
                    for file_path in sorted(self.mode_dir.glob(f"**/{class_name}/{patient_id}/*"))
                ]
                logger.info(f"Found {len(images_per_class[class_index])} samples for mode '{self.mode}' with sample_idx filter and class {class_name}.")
            else:
                images_per_class[class_index] = []
                for file_path in sorted(self.mode_dir.glob(f"**/{class_name}/*")):
                    images_per_class[class_index].append(file_path)


        images_per_class = self.replicate_images(images_per_class)
        samples = [(path, class_index)
            for class_index in images_per_class.keys()
            for path in images_per_class[class_index]]
        if len(samples) == 0:
            raise ValueError(f"No samples found in '{self.mode_dir}'.")
        return samples


    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        sample_path, label = self.samples[index]
        img = Image.open(sample_path).convert("RGB")

        transform = v2.Compose([v2.ToImage(),
                                v2.ToDtype(torch.float32, scale=True),
                                v2.Resize(size=(512, 512), antialias=True),
                                v2.ToDtype(torch.float32, scale=True),
                                # These numbers are the normalization of ImageNet-1k RGB channels,
                                # which is the dataset used to pretrain some of the models.
                                # We may want to change this to actual mean and std of our dataset
                                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                                get_random_transform(self.transform_operations) if self.transform_operations else v2.Lambda(lambda x: x)
        ])
        tensor = transform(img)

        return tensor, label, str(sample_path)

