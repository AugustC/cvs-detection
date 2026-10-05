import os
import shutil
from logger import logger
from sklearn.model_selection import train_test_split
from pathlib import Path
import argparse

def tran_val_test_split(seed = 42, test_size=0.2, val_size=0.1, input_path = 'data/processed', output_path = 'data/ml_train'):
    input_path = Path(input_path)
    output_path = Path(output_path)

    classes = [d for d in os.listdir(input_path) if os.path.isdir(input_path / d)]
    logger.info(f"Found classes: {classes}")

    train_count = 0
    val_count = 0
    test_count = 0
    for class_name in classes:
        logger.info(f"Processing class: {class_name}")
        Path(output_path / "train" / class_name).mkdir(parents=True, exist_ok=True)
        Path(output_path / "val" / class_name).mkdir(parents=True, exist_ok=True)
        Path(output_path / "test" / class_name).mkdir(parents=True, exist_ok=True)

        images = list((input_path / class_name).glob("*"))
        patients = list({str(x.stem).split("_")[1] for x in images})

        train_val, test = train_test_split(patients, test_size=test_size, random_state=seed)
        if val_size > 0:
            train, val = train_test_split(train_val, test_size=val_size, random_state=seed)
        else:
            train, val = train_val, []

        # Move/Copy files
        for patient in train:
            logger.info(f"Copying train images for patient: {patient}")
            frames = list((input_path / class_name).glob(f"*_{patient}_frame_*"))
            for img in frames:
                shutil.copy(img, output_path / "train" / class_name)
        for patient in val:
            logger.info(f"Copying val images for patient: {patient}")
            frames = list((input_path / class_name).glob(f"*_{patient}_frame_*"))
            for img in frames:
                shutil.copy(img, output_path / "val" / class_name)
        for patient in test:
            logger.info(f"Copying test images for patient: {patient}")
            frames = list((input_path / class_name).glob(f"*_{patient}_frame_*"))
            for img in frames:
                shutil.copy(img, output_path / "test" / class_name)
        train_count += len(train)
        val_count += len(val)
        test_count += len(test)
        logger.info(f"Class '{class_name}': {len(train)} train, {len(val)} val, {len(test)} test images.")

    logger.info("Completed dataset split:")
    logger.info(f"Training set size: {train_count}")
    logger.info(f"Validation set size: {val_count}")
    logger.info(f"Test set size: {test_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split dataset into train, val, and test sets.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--test_size", type=float, default=0.2, help="Proportion of the dataset to include in the test split.")
    parser.add_argument("--val_size", type=float, default=0.1, help="Proportion of the training set to include in the validation split.")
    parser.add_argument("--input_path", type=str, default="data/processed", help="Path to the input dataset.")
    parser.add_argument("--output_path", type=str, default="data/ml_train", help="Path to save the split datasets.")

    args = parser.parse_args()

    tran_val_test_split(seed=args.seed,
                        test_size=args.test_size,
                        val_size=args.val_size,
                        input_path=args.input_path,
                        output_path=args.output_path)
