# 影像資料集
import numpy as np 
import pandas as pd 
from PIL import Image
from torch.utils.data import Dataset
import torch 
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import os 
# 遠照、特寫、隨機裁切
class MultiLabelDataset(Dataset):
    def __init__(self, image_folders, csv_file, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.label_columns = [str(i) for i in range(1,14)]
        self.image_folders = image_folders if isinstance(image_folders, list) else [image_folders]
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        image_path = str(self.df.iloc[idx]["image_path"]) # csv
        if os.path.isabs(image_path) and os.path.exists(image_path):
            img_path = image_path
        else:
            img_path = None
            for folder in self.image_folders:
                candidate = os.path.join(folder, image_path)
                if os.path.exists(candidate):
                    img_path = candidate
                    break
                candidate = os.path.join(folder, os.path.basename(image_path))
                if os.path.exists(candidate):
                    img_path = candidate
                    break
        if img_path is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = Image.open(img_path).convert("RGB")
        labels = self.df.iloc[idx][self.label_columns].values.astype("float32")
        labels = torch.tensor(labels)
        if self.transform:
            image = self.transform(image)
        return image, labels


# 影像增強
train_transform = transforms.Compose([
    transforms.Resize((224,224), interpolation= InterpolationMode.LANCZOS),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness = 0.2, contrast = 0.2, saturation = 0.2),
    transforms.ToTensor()
])

test_transform = valid_transform = transforms.Compose([
    transforms.Resize((224,224), interpolation= InterpolationMode.LANCZOS),
    transforms.ToTensor()
])

train_dataset = MultiLabelDataset(image_folders=[r"C:\Users\user\Desktop\Rice diseases - pests.v15i.coco\train"],csv_file=rf"dataset\train.csv", transform=train_transform)
valid_dataset = MultiLabelDataset(image_folders=[r"C:\Users\user\Desktop\Rice diseases - pests.v15i.coco\valid"],csv_file=rf"dataset\valid.csv", transform=valid_transform)
test_dataset = MultiLabelDataset(image_folders=[r"C:\Users\user\Desktop\Rice diseases - pests.v15i.coco\test"],csv_file=rf"dataset\test.csv", transform=test_transform)
pos = train_dataset.df.loc[:,train_dataset.label_columns].sum(axis=0).values
pos_weight = torch.tensor((train_dataset.df.shape[0]-pos)/pos) 

# segemented_train_dataset = MultiLabelDataset(image_folders=[r"C:\Users\user\Desktop\Rice diseases - pests.v15i.coco\save_mask\images"],csv_file="train.csv", transform=train_transform)
augmented_train_dataset = MultiLabelDataset(
    image_folders=[rf"C:\Users\user\Desktop\Rice diseases - pests.v15i.coco\train", 
                   rf"C:\Users\user\Desktop\shitai\train_images"]
    ,csv_file=rf"C:\Users\user\Desktop\shitai\train_augmented\train_augmented.csv", transform=train_transform)
aug_pos = augmented_train_dataset.df.loc[:,train_dataset.label_columns].sum(axis=0).values
aug_pos_weight = torch.tensor((augmented_train_dataset.df.shape[0]-aug_pos)/aug_pos) 
    

