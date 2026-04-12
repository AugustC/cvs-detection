from cvs_detection.pipelines.train_evaluate import TrainEvaluatePipeline
import hydra
from omegaconf import DictConfig

@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg : DictConfig) -> None:
    train_pipeline = TrainEvaluatePipeline(cfg)
    train_pipeline.run(cfg)

if __name__ == "__main__":
    main()
