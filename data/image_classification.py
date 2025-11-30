from torch.utils.data import Dataset
import pandas as pd
from PIL import Image

import kagglehub
import os

import logging

import torchvision



class KaggleCatsAndDogs(Dataset):
    def __init__(self, df: pd.DataFrame, class_list: list, transform: torchvision.transforms):
        self.df = df
        self.transform = transform
        self.class_list = class_list

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        image = Image.open(self.df.iloc[index].image_path).convert('RGB')
        label = self.class_list.index(self.df.iloc[index].label)

        if self.transform:
            image = self.transform(image)

        return image, label
    
    @staticmethod
    def load_df() -> pd.DataFrame:
        dataset_path = kagglehub.dataset_download('bhavikjikadara/dog-and-cat-classification-dataset')
        logging.info('Data source import complete.')
        directory = os.path.join(dataset_path, 'PetImages')
        logging.info(f"Subdirectories in {dataset_path} \n {os.listdir(directory)}")

        images = []
        labels = []

        try:
            for foldr in os.listdir(directory):
                for filee in os.listdir(os.path.join(directory, foldr)):
                    images.append(os.path.join(foldr, filee))
                    labels.append(foldr)
            
        except Exception as e:
            logging.error(f'Error: {e}')

        df = pd.DataFrame({
            'image': images,
            'label': labels
            })
        return df