import torch
from torchvision import transforms
import os
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from collections import Counter
import albumentations as A
from albumentations.pytorch import ToTensorV2

class ArchitectureDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None, is_train=True):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.is_train = is_train
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            if isinstance(self.transform, A.Compose):
                img = np.array(img)
                transformed = self.transform(image=img)
                img = transformed['image']
            else:
                img = self.transform(img)
            
        return img, label

def create_balanced_splits(root_dir, test_size=0.1, val_size=0.2, random_state=42):
    """
    Create balanced splits ensuring equal number of images per class
    """
    class_images = {cls: [] for cls in [
        'AmericanFoursquareArchitecture',
        'ArtArchitecture', 
        'ByzantineArchitecture',
        'GothicArchitecture',
        'InternationalStyle'
    ]}
    
    # Collect all images with validation
    for class_name in class_images.keys():
        class_dir = os.path.join(root_dir, class_name)
        if not os.path.exists(class_dir):
            print(f"Warning: Directory {class_dir} does not exist")
            continue
            
        for img_file in os.listdir(class_dir):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(class_dir, img_file)
                try:
                    # Verify image can be opened and has valid dimensions
                    with Image.open(img_path) as img:
                        img.verify()
                        if img.size[0] < 32 or img.size[1] < 32:  # Skip very small images
                            continue
                    class_images[class_name].append(img_path)
                except Exception as e:
                    print(f"Warning: Could not load image {img_path}: {str(e)}")
    
    # Find minimum number of images per class
    min_images = min(len(images) for images in class_images.values())
    print(f"\nMinimum images per class: {min_images}")
    
    if min_images == 0:
        raise ValueError("No valid images found in one or more classes")
    
    train_images, train_labels = [], []
    val_images, val_labels = [], []
    test_images, test_labels = [], []
    
    # Create balanced splits for each class
    for class_idx, class_name in enumerate(class_images.keys()):
        class_img_paths = class_images[class_name][:min_images]
        
        # First split: test set
        temp_train, test = train_test_split(
            class_img_paths, 
            test_size=test_size,
            random_state=random_state
        )
        
        # Second split: validation set from remaining data
        train, val = train_test_split(
            temp_train, 
            test_size=val_size/(1-test_size), 
            random_state=random_state
        )
        
        train_images.extend(train)
        train_labels.extend([class_idx] * len(train))
        val_images.extend(val)
        val_labels.extend([class_idx] * len(val))
        test_images.extend(test)
        test_labels.extend([class_idx] * len(test))
    
    # Verify class distribution
    print("\nClass distribution in splits:")
    print("Train:", Counter(train_labels))
    print("Validation:", Counter(val_labels))
    print("Test:", Counter(test_labels))
    
    return (train_images, train_labels), (val_images, val_labels), (test_images, test_labels)

def get_transforms(mean=None, std=None):
    mean = mean if mean is not None else [0.485, 0.456, 0.406]  # ImageNet stats
    std = std if std is not None else [0.229, 0.224, 0.225]    # ImageNet stats

    train_transform = A.Compose([
        A.RandomResizedCrop(224, 224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Rotate(limit=15, p=0.3),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Resize(256, 256),
        A.CenterCrop(224, 224),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ])
    
    return train_transform, val_transform

def compute_stats(dataset, batch_size=32, num_workers=4):
    """
    Compute mean and std of dataset channels (RGB)
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False
    )
    
    mean = torch.zeros(3)
    std = torch.zeros(3)
    
    with torch.no_grad():
        for images, _ in loader:
            batch_samples = images.size(0)
            images = images.view(batch_samples, 3, -1)
            mean += images.mean(2).sum(0)
            std += images.std(2).sum(0)
    
    mean /= len(loader.dataset)
    std /= len(loader.dataset)
    
    return mean.tolist(), std.tolist()

def verify_dataset(dataset, num_samples=5):
    """
    Verify dataset by displaying sample images
    """
    plt.figure(figsize=(15, 3))
    for i in range(num_samples):
        img, label = dataset[i]
        if isinstance(img, torch.Tensor):
            img = img.permute(1, 2, 0).cpu().numpy()
            # Denormalize
            img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img = np.clip(img, 0, 1)
        plt.subplot(1, num_samples, i+1)
        plt.imshow(img)
        plt.title(f'Label: {label}')
        plt.axis('off')
    plt.show()

def main():
    root_dir = '../data_processed'
    
    # Create balanced splits
    (train_images, train_labels), (val_images, val_labels), (test_images, test_labels) = \
        create_balanced_splits(root_dir)
    
    print(f"\nDataset sizes:")
    print(f"Train set: {len(train_images)} images")
    print(f"Validation set: {len(val_images)} images")
    print(f"Test set: {len(test_images)} images")
    
    # Calculate dataset statistics
    temp_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor()
    ])
    temp_dataset = ArchitectureDataset(train_images, train_labels, transform=temp_transform)
    train_mean, train_std = compute_stats(temp_dataset)
    print(f"\nDataset statistics:")
    print(f"Mean: {train_mean}")
    print(f"Std: {train_std}")
    
    # Create datasets with proper normalization
    train_transform, val_transform = get_transforms(mean=train_mean, std=train_std)
    train_dataset = ArchitectureDataset(train_images, train_labels, transform=train_transform, is_train=True)
    val_dataset = ArchitectureDataset(val_images, val_labels, transform=val_transform, is_train=False)
    test_dataset = ArchitectureDataset(test_images, test_labels, transform=val_transform, is_train=False)
    
    # Verify datasets
    print("\nVerifying train dataset samples:")
    verify_dataset(train_dataset)
    print("\nVerifying validation dataset samples:")
    verify_dataset(val_dataset)
    print("\nVerifying test dataset samples:")
    verify_dataset(test_dataset)

if __name__ == "__main__":
    main()