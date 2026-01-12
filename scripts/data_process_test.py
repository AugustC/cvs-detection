from src.cvs_detection.data_processing.get_images_from_source import get_images_from_source
from src.cvs_detection.data_processing.resize_and_normalize import resize_and_normalize
from dotenv import load_dotenv

load_dotenv()

get_images_from_source("equipment")

resize_and_normalize(target_size=(224, 224),
                     input_dir='data/',
                     output_dir='data/processed/')
