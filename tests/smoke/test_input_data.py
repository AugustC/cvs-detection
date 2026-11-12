from cvs_detection.data_processing.dataset_loader import DatasetLoader, PatientLoader
from torch.utils.data import DataLoader
from omegaconf import DictConfig
import hydra


@hydra.main(version_base=None, config_path="../../config", config_name="config")
def test_input_data_size(cfg: DictConfig):
    dataset = DatasetLoader(root_dir=cfg.dataset.root,
                            mode="all",
                            transform_operations=cfg.transformations if "transformations" in cfg else {})

    print(f"Found {dataset.__len__()} samples in the dataset.")

    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

    for inputs, labels, _ in loader:
        print(f"Input batch size: {inputs.size()}")
        print(f"Labels batch size: {labels.size()}")
        print(f"Get first dimension of size: {inputs.size(0)}")

if __name__ == "__main__":
    test_input_data_size()

