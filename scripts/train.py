from cvs_detection.classification.pipeline import ClassificationPipeline
import hydra
from omegaconf import DictConfig

@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg : DictConfig) -> float:
    train_pipeline = ClassificationPipeline(cfg)
    metric = train_pipeline.run(cfg)
    return metric

if __name__ == "__main__":
    main()
