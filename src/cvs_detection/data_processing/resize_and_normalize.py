import os
from logger import logger
from torchvision import transforms
import torch
from PIL import Image
from pathlib import Path
import pandas as pd
import argparse

def get_random_patient_image(input_dir: str = 'data'):
    """
    Get one random image per patient from the input directory.
    """
    logger.info(f"Getting one random image per patient from {input_dir}...")
    paths = [str(p) for p in Path(input_dir).rglob('*.png')]

    df = pd.DataFrame(paths, columns=['filepath'])
    df['group_id'] = df['filepath'].apply(lambda x: Path(x).name.split('_frame_')[0])
    sampled_df = df.groupby('group_id').sample(n=1, random_state=42)
    final_paths = sampled_df['filepath'].tolist()
    logger.info(f"Selected {len(final_paths)} unique images.")

    return final_paths

def calculate_stats_from_list(image_paths, target_size=(224, 224)):
    """
    Calculates mean and std of a list of image paths.
    """
    logger.info(f"Calculating stats on {len(image_paths)} images...")

    # Transform and convert to tensors for calculation
    calc_transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor()
    ])

    channels_sum = torch.zeros(3)
    channels_sq_sum = torch.zeros(3)
    count = 0

    # For each image, apply the transform and accumulate the sum and squared sum
    for path in image_paths:
        try:
            img = Image.open(path).convert('RGB')
            tensor = calc_transform(img)

            channels_sum += torch.mean(tensor, dim=[1, 2])
            channels_sq_sum += torch.mean(tensor**2, dim=[1, 2])
            count += 1
        except Exception as e:
            logger.error(f"Skipping bad file during calc: {path}. Error: {e}")

    mean = channels_sum / count
    std = (channels_sq_sum / count - mean ** 2) ** 0.5

    return mean, std

def resize_and_normalize(target_size: tuple[int, int],
                         input_dir: str = 'data',
                         output_dir: str = 'data/processed'):
    """
        Resize and normalize images to the target size and save them to the output directory.

        Parameters:
            target_size (tuple[int, int]): The desired size (width, height) for the images.
            input_dir (str): The directory containing the original images.
            output_dir (str): The directory to save the resized images.
    """

    logger.info("Getting images")
    paths = [str(p) for p in Path(input_dir).rglob('*.png')]
    df = pd.DataFrame(paths, columns=['filepath'])

    logger.info("Calculating mean and std for normalization")
    df_sample = get_random_patient_image(input_dir=input_dir)
    mean, std = calculate_stats_from_list(df_sample, target_size=target_size)
    logger.info(f"Calculated mean: {mean}, std: {std}")

    transformation_pipeline = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    # Create output directories if they don't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if not os.path.exists(os.path.join(output_dir, 'cvs')):
        os.makedirs(os.path.join(output_dir, 'cvs'))
    if not os.path.exists(os.path.join(output_dir, 'no_cvs')):
        os.makedirs(os.path.join(output_dir, 'no_cvs'))

    # Transform and save each image from input dir
    for i, row in df.iterrows():
        try:
            img = Image.open(row['filepath']).convert('RGB')
            transformed_img = transformation_pipeline(img)

            # Construct a filename and save as .pt extension
            file_path = row['filepath'].replace(input_dir, '').lstrip(os.sep)
            filename = Path(output_dir, file_path).with_suffix('.pt')

            torch.save(transformed_img, filename)

            if i % 100 == 0:
                logger.info(f"Saved {i}/{len(df)}: {filename}")

        except Exception as e:
            print(f"Failed to process {row["path"]}: {e}")

if __name__ == "__main__":
    args = argparse.ArgumentParser(description="Resize and normalize images")
    args.add_argument("--target_size", type=int, nargs=2, required=True, help="Target size (width height) for resizing images")
    args.add_argument("--input_dir", type=str, default="data/raw", help="Input directory containing original images")
    args.add_argument("--output_dir", type=str, default="data/processed", help="Output directory to save processed images")
    parsed_args = args.parse_args()

    resize_and_normalize(tuple(parsed_args.target_size),
                         input_dir=parsed_args.input_dir,
                         output_dir=parsed_args.output_dir)
