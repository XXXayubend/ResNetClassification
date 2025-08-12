import torch
from torchvision import transforms
import os
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from collections import Counter
import random

class ArchitectureDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            img = Image.open(img_path).convert('RGB') 
            if self.transform:
                img = self.transform(img)
            return img, label
        except Exception as e:
            print(f"Error loading image {img_path}: {str(e)}")
            # Return default RGB image (blanche)
            img = Image.new('RGB', (224, 224), color=(255, 255, 255)) 
            if self.transform:
                img = self.transform(img)
            return img, label

def compute_stats(dataset, batch_size=32, num_workers=4):
    """Calcule la moyenne et l'écart-type pour les images RGB"""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False
    )
    
    mean = torch.zeros(3)
    std = torch.zeros(3)
    nb_samples = 0
    
    for images, _ in loader:
        # Vérifier que les images ont 3 canaux
        if images.size(1) != 3:
            raise ValueError("Les images doivent être RGB (3 canaux)")
        
        batch_samples = images.size(0)
        images = images.view(batch_samples, 3, -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        nb_samples += batch_samples
    
    mean /= nb_samples
    std /= nb_samples
    
    return mean.tolist(), std.tolist()

def get_transforms(mean=None, std=None):
    """Crée les transformations pour ResNet avec images 640x640 en entrée"""
    # Utilisation des stats ImageNet par défaut si non fournies
    if mean is None or std is None:
        mean = [0.485, 0.456, 0.406] 
        std = [0.229, 0.224, 0.225]   

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    return train_transform, val_transform

def create_balanced_splits(root_dir, test_size=0.1, val_size=0.2, random_state=42):
    """Crée des splits équilibrés avec mélange aléatoire"""
    class_to_idx = {
        'AmericanFoursquareArchitecture': 0,
        'ArtArchitecture': 1,
        'ByzantineArchitecture': 2,
        'GothicArchitecture': 3,
        'InternationalStyle': 4
    }
    
    class_images = {cls: [] for cls in class_to_idx.keys()}
    
    for class_name in class_to_idx.keys():
        class_dir = os.path.join(root_dir, class_name)
        if not os.path.exists(class_dir):
            print(f"Warning: Directory {class_dir} does not exist")
            continue
            
        images = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(images)
        class_images[class_name] = images
    
    min_images = min(len(imgs) for imgs in class_images.values())
    print(f"\nMinimum images per class: {min_images}")
    
    train_images, train_labels = [], []
    val_images, val_labels = [], []
    test_images, test_labels = [], []
    
    for class_name, images in class_images.items():
        if not images:
            continue
            
        images = images[:min_images]
        label = class_to_idx[class_name]
        
        temp_train, test = train_test_split(images, test_size=test_size, 
                                          random_state=random_state, shuffle=True)
        train, val = train_test_split(temp_train, test_size=val_size/(1-test_size),
                                    random_state=random_state, shuffle=True)
        
        train_images.extend(train)
        train_labels.extend([label] * len(train))
        val_images.extend(val)
        val_labels.extend([label] * len(val))
        test_images.extend(test)
        test_labels.extend([label] * len(test))
    
    def shuffle_data(images, labels):
        combined = list(zip(images, labels))
        random.shuffle(combined)
        return zip(*combined)
    
    train_images, train_labels = shuffle_data(train_images, train_labels)
    val_images, val_labels = shuffle_data(val_images, val_labels)
    test_images, test_labels = shuffle_data(test_images, test_labels)
    
    print("\nClass distribution in splits:")
    print("Train:", Counter(train_labels))
    print("Validation:", Counter(val_labels))
    print("Test:", Counter(test_labels))
    
    return (train_images, train_labels), (val_images, val_labels), (test_images, test_labels)

def verify_dataset(dataset, mean, std, num_classes=5):
    """Vérification pour les images RGB"""
    plt.figure(figsize=(15, 10))
    
    class_examples = {}
    for i in range(len(dataset)):
        img, label = dataset[i]
        if label not in class_examples:
            try:
                orig_img = Image.open(dataset.image_paths[i]).convert('RGB')
                orig_img = transforms.Resize(256)(orig_img)
                orig_img = transforms.CenterCrop(224)(orig_img)
                orig_img = transforms.ToTensor()(orig_img)
                
                class_examples[label] = {
                    'original': orig_img,
                    'normalized': img,
                    'class_name': os.path.basename(os.path.dirname(dataset.image_paths[i]))
                }
                if len(class_examples) == num_classes:
                    break
            except Exception as e:
                print(f"Error processing image {dataset.image_paths[i]}: {str(e)}")
                continue
    
    for i, label in enumerate(sorted(class_examples.keys())):
        example = class_examples[label]
        
        orig_img = example['original'].numpy().transpose(1, 2, 0)
        plt.subplot(2, num_classes, i+1)
        plt.imshow(orig_img)
        plt.title(f'Original\n{example["class_name"]}')
        plt.axis('off')
        
        norm_img = example['normalized'].numpy().transpose(1, 2, 0)
        norm_img = norm_img * std + mean
        norm_img = np.clip(norm_img, 0, 1)
        
        plt.subplot(2, num_classes, num_classes + i + 1)
        plt.imshow(norm_img)
        plt.title(f'Normalized+Denorm\nLabel: {label}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    root_dir = '../outputs_2'
    
    (train_images, train_labels), (val_images, val_labels), (test_images, test_labels) = create_balanced_splits(root_dir)
    
    print(f"\nDataset sizes:")
    print(f"Train: {len(train_images)} images")
    print(f"Validation: {len(val_images)} images")
    print(f"Test: {len(test_images)} images")
    
    temp_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    temp_dataset = ArchitectureDataset(train_images, train_labels, temp_transform)
    train_mean, train_std = compute_stats(temp_dataset)
    print(f"\nDataset statistics:")
    print(f"Mean: {train_mean}")
    print(f"Std: {train_std}")
    
    train_transform, val_transform = get_transforms(mean=train_mean, std=train_std)
    train_dataset = ArchitectureDataset(train_images, train_labels, train_transform)
    val_dataset = ArchitectureDataset(val_images, val_labels, val_transform)
    test_dataset = ArchitectureDataset(test_images, test_labels, val_transform)
    
    print("\n=== EXAMPLES PER CLASS ===")
    print("Training set samples:")
    verify_dataset(train_dataset, mean=train_mean, std=train_std)
    
    print("\nValidation set samples:")
    verify_dataset(val_dataset, mean=train_mean, std=train_std)
    
    print("\nTest set samples:")
    verify_dataset(test_dataset, mean=train_mean, std=train_std)
    
    print("\nFirst 5 training samples:")
    for i in range(5):
        img, label = train_dataset[i]
        print(f"Sample {i}: Label {label} - Shape: {img.shape}")

if __name__ == "__main__":
    main()