import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Fix OpenMP conflict

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from PIL import Image

# Custom Dataset for CSV-based Fashion MNIST
class FashionMNIST_CSV(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        label = int(row.iloc[0])  # Fixed FutureWarning
        image = np.array(row[1:], dtype=np.uint8).reshape(28, 28)
        image = Image.fromarray(image, mode='L')  # Convert to PIL grayscale image

        if self.transform:
            image = self.transform(image)

        return image, label

# Transformations
transform = transforms.Compose([
    transforms.Resize((32, 32)),                    # Resize image
    transforms.Grayscale(num_output_channels=3),    # Convert to RGB
    transforms.ToTensor(),                          # Convert to tensor [0,1]
    transforms.Normalize([0.5, 0.5, 0.5],            # Normalize to [-1,1]
                         [0.5, 0.5, 0.5])
])

# Dataset and DataLoader
dataset = FashionMNIST_CSV(r'C:\Users\beulah\PycharmProjects\deeplearning_skill\lab\exp1\fashion-mnist_test.csv', transform=transform)
data_loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

# Function to show images
def show_images(images, labels):
    images = images * 0.5 + 0.5  # De-normalise from [-1,1] to [0,1]
    grid_img = torchvision.utils.make_grid(images, nrow=4, padding=2)
    npimg = grid_img.numpy().transpose((1, 2, 0))
    plt.figure(figsize=(8, 8))
    plt.imshow(npimg)
    plt.axis('off')
    plt.title("Fashion-MNIST Batch Sample")
    plt.show()

# Immediately show one batch
data_iter = iter(data_loader)
images, labels = next(data_iter)
show_images(images, labels)
