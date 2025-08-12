import torch
import torch.nn as nn
from torchvision import transforms
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time
import copy
import numpy as np
import random
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from data_preprocessing import create_balanced_splits, ArchitectureDataset, get_transforms, compute_stats
from resnet_model import OptimizedResNetArch
import matplotlib.pyplot as plt
import json
import os
import sys
import yaml
from pathlib import Path

def set_seed(seed=42):
    """Fix all random seeds for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def load_config(config_path='config.yaml'):
    """Charge la configuration et convertit les types correctement."""
    try:
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        def convert_types(obj):
            if isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(item) for item in obj]
            elif isinstance(obj, str):
                if obj.replace('.', '').replace('e-', '').replace('e', '').isdigit():
                    return float(obj) if '.' in obj or 'e' in obj.lower() else int(obj)
                return obj
            return obj
        
        return convert_types(config)
    except Exception as e:
        print(f"Erreur lors du chargement de la config : {e}")
        sys.exit(1)

def load_datasets(data_dir='../outputs_2'):
    """Load and preprocess datasets with error handling"""
    try:
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory {data_dir} not found")
            
        # Load data splits
        (train_images, train_labels), (val_images, val_labels), (test_images, test_labels) = create_balanced_splits(data_dir)
        
        # Compute normalization stats
        temp_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor()
        ])
        temp_dataset = ArchitectureDataset(train_images, train_labels, temp_transform)
        mean, std = compute_stats(temp_dataset)
        
        # Get final transforms
        train_transform, val_transform = get_transforms(mean=mean, std=std)
        
        # Create datasets
        train_dataset = ArchitectureDataset(train_images, train_labels, train_transform)
        val_dataset = ArchitectureDataset(val_images, val_labels, val_transform)
        test_dataset = ArchitectureDataset(test_images, test_labels, val_transform)
        
        # Define class names
        class_names = [
            'AmericanFoursquareArchitecture',
            'ArtArchitecture',
            'ByzantineArchitecture',
            'GothicArchitecture',
            'InternationalStyle'
        ]
        
        return train_dataset, val_dataset, test_dataset, class_names
        
    except Exception as e:
        print(f"Error loading datasets: {e}")
        sys.exit(1)

def initialize_model(num_classes=5, device='cuda'):
    """Initialize model with proper device placement"""
    try:
        model = OptimizedResNetArch(num_classes=num_classes)
        return model.to(device)
    except Exception as e:
        print(f"Error initializing model: {e}")
        sys.exit(1)

def unfreeze_layers(model, epoch):
    """Unfreeze layers more gradually"""
    if epoch == 15:
        for name, param in model.named_parameters():
            if 'layer4.3' in name or 'layer4.2' in name:
                param.requires_grad = True
    elif epoch == 40:
        for name, param in model.named_parameters():
            if 'layer4.1' in name:
                param.requires_grad = True
    elif epoch == 60:
        for name, param in model.named_parameters():
            if 'layer4' in name:
                param.requires_grad = True

def save_checkpoint(epoch, model, optimizer, scheduler, best_acc, path):
    """Save training checkpoint"""
    try:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_acc': best_acc,
        }, path)
    except Exception as e:
        print(f"Error saving checkpoint: {e}")

def train_model(model, dataloaders, criterion, optimizer, scheduler, num_epochs=25, device='cuda', checkpoint_dir='checkpoints'):
    """Main training loop with improved features"""
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    history = {
        'train': {'loss': [], 'acc': [], 'lr': []},
        'val': {'loss': [], 'acc': []}
    }
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs-1}')
        print('-' * 10)
        
        unfreeze_layers(model, epoch)
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            all_preds = []
            all_labels = []

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    if phase == 'train':
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        
                        for name, param in model.named_parameters():
                            if param.grad is not None and torch.isnan(param.grad).any():
                                print(f"NaN gradient detected in {name}")
                                param.grad.data = torch.zeros_like(param.grad.data)
                        
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)
            
            history[phase]['loss'].append(epoch_loss)
            history[phase]['acc'].append(epoch_acc.item())
            
            if phase == 'train':
                history[phase]['lr'].append(optimizer.param_groups[0]['lr'])

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best_model.pth'))
                
                if epoch > 0:
                    print("\nClassification Report:")
                    print(classification_report(all_labels, all_preds))
                    
                    plt.figure(figsize=(10, 8))
                    sns.heatmap(confusion_matrix(all_labels, all_preds), annot=True, fmt='d')
                    plt.savefig(os.path.join(checkpoint_dir, 'confusion_matrix.png'))
                    plt.close()
        
        if epoch % 5 == 0:
            save_checkpoint(
                epoch, model, optimizer, scheduler, best_acc,
                os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
            )
        
        scheduler.step(history['val']['loss'][-1])
        print(f"Current LR: {optimizer.param_groups[0]['lr']}")
        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed//60:.0f}m {time_elapsed%60:.0f}s')
    print(f'Best val Acc: {best_acc:.4f}')

    model.load_state_dict(best_model_wts)
    return model, history

def save_results(model, history, save_dir='results'):
    """Save training results with error handling"""
    try:
        os.makedirs(save_dir, exist_ok=True)
        
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.plot(history['train']['acc'], label='Train')
        plt.plot(history['val']['acc'], label='Validation')
        plt.title('Accuracy')
        plt.legend()
        
        plt.subplot(1, 3, 2)
        plt.plot(history['train']['loss'], label='Train')
        plt.plot(history['val']['loss'], label='Validation')
        plt.title('Loss')
        plt.legend()
        
        plt.subplot(1, 3, 3)
        plt.plot(history['train']['lr'], label='Learning Rate')
        plt.title('Learning Rate')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_curves.png'))
        plt.close()
        
        torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))
        with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f)
            
    except Exception as e:
        print(f"Error saving results: {e}")

def evaluate_model(model, dataloader, device, class_names):
    """Comprehensive model evaluation"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    print("\nFinal Evaluation Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion_matrix(all_labels, all_preds), 
                annot=True, fmt='d', 
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.savefig('results/final_confusion_matrix.png')
    plt.close()

def main():
    """Main function with improved error handling and configuration"""
    set_seed()
    
    config = load_config()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    try:
        # Load datasets with class names
        train_dataset, val_dataset, test_dataset, class_names = load_datasets(config['data']['data_dir'])
        
        # Create data loaders
        dataloaders = {
            'train': DataLoader(
                train_dataset,
                batch_size=config['training']['batch_size'],
                shuffle=True,
                num_workers=config['data']['num_workers'],
                pin_memory=True
            ),
            'val': DataLoader(
                val_dataset,
                batch_size=config['training']['batch_size'],
                shuffle=False,
                num_workers=config['data']['num_workers'],
                pin_memory=True
            ),
            'test': DataLoader(
                test_dataset,
                batch_size=config['training']['batch_size'],
                shuffle=False,
                num_workers=config['data']['num_workers'],
                pin_memory=True
            )
        }
        
        # Initialize model
        model = initialize_model(
            num_classes=config['model']['num_classes'],
            device=device
        )
        
        # Setup training components
        criterion = nn.CrossEntropyLoss()
        
        # Configure optimizer with layer-specific learning rates
        optimizer = optim.AdamW([
            {'params': [p for n,p in model.named_parameters() if 'layer4.2' in n], 'lr': config['optimizer']['lr_layer4_2']},
            {'params': [p for n,p in model.named_parameters() if 'layer4.3' in n], 'lr': config['optimizer']['lr_layer4_3']},
            {'params': [p for n,p in model.named_parameters() if 'fc' in n], 'lr': config['optimizer']['lr_fc']}
        ])
        
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config['scheduler']['factor'],
            patience=config['scheduler']['patience'],
            min_lr=config['scheduler']['min_lr'],
            verbose=True
        )
        
        # Train model
        model, history = train_model(
            model,
            dataloaders,
            criterion,
            optimizer,
            scheduler,
            num_epochs=config['training']['num_epochs'],
            device=device,
            checkpoint_dir=config['training']['checkpoint_dir']
        )
        
        # Save final results
        save_results(model, history, save_dir=config['training']['save_dir'])
        
        # Final evaluation on test set
        print("\nFinal Test Set Evaluation:")
        evaluate_model(model, dataloaders['test'], device, class_names)
        
    except Exception as e:
        print(f"Error in main execution: {e}")
        sys.exit(1)
        
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == '__main__':
    main()