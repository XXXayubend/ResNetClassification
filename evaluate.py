import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
import os
import sys
from sklearn.metrics import (classification_report, confusion_matrix,
                            precision_score, recall_score, f1_score,
                            accuracy_score)
from data_preprocessing import ArchitectureDataset, get_transforms, create_balanced_splits
import yaml
from resnet_model import OptimizedResNetArch
import argparse

def load_config(config_path='config.yaml'):
    """Charge la configuration avec valeurs par défaut"""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    config.setdefault('data', {})
    config['data'].setdefault('mean', [0.485, 0.456, 0.406])
    config['data'].setdefault('std', [0.229, 0.224, 0.225])
    config.setdefault('training', {})
    config['training'].setdefault('batch_size', 32)
    config['data'].setdefault('num_workers', 4)
    config.setdefault('model', {})
    config['model'].setdefault('num_classes', 5)
    
    return config

def load_datasets(data_dir, mean=None, std=None):
    """Charge le dataset de test en utilisant create_balanced_splits"""
    _, test_transform = get_transforms(mean=mean, std=std)
    (_, _), (_, _), (test_images, test_labels) = create_balanced_splits(data_dir)
    
    if not test_images:
        raise ValueError(f"Aucune image de test trouvée dans {data_dir}")
    
    return ArchitectureDataset(test_images, test_labels, test_transform)

def load_model(model_path, config, device='cuda'):
    """Charge le modèle pré-entraîné"""
    model = OptimizedResNetArch(num_classes=config['model']['num_classes'])
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model

def evaluate_model(model, dataloader, device, class_names):
    """Évaluation complète du modèle"""
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return all_labels, all_preds, all_probs

def generate_visual_report(labels, preds, class_names, save_dir):
    """Génère un rapport visuel complet"""
    plt.figure(figsize=(18, 12))
    plt.suptitle("Rapport d'Évaluation du Modèle ResNet50", fontsize=16, y=1.02)
    
    # # 1. Matrice de confusion
    # plt.subplot(2, 2, 1)
    # cm = confusion_matrix(labels, preds)
    # sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
    #             xticklabels=class_names,
    #             yticklabels=class_names)
    # plt.title('Matrice de Confusion', pad=15)
    # plt.xlabel('Prédictions', labelpad=10)
    # plt.ylabel('Vraies étiquettes', labelpad=10)
    # plt.xticks(rotation=45, ha='right')
    
    # 2. Métriques par classe
    report = classification_report(labels, preds, target_names=class_names, output_dict=True)
    df_report = pd.DataFrame(report).transpose().drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
    
    plt.subplot(2, 2, 2)
    df_report[['precision', 'recall', 'f1-score']].plot(kind='bar', ax=plt.gca(), width=0.8)
    plt.title('Métriques par Classe', pad=15)
    plt.xlabel('Classes', labelpad=10)
    plt.ylabel('Score', labelpad=10)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.1)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    
    # 3. Métriques globales
    plt.subplot(2, 2, 4)
    global_metrics = {
        'Accuracy': accuracy_score(labels, preds),
        'Precision\n(moyenne)': precision_score(labels, preds, average='macro'),
        'Recall\n(moyenne)': recall_score(labels, preds, average='macro'),
        'F1-score\n(moyenne)': f1_score(labels, preds, average='macro')
    }
    
    colors = ['#4c72b0', '#55a868', '#c44e52', '#8172b2']
    bars = plt.bar(global_metrics.keys(), global_metrics.values(), color=colors)
    plt.title('Métriques Globales', pad=15)
    plt.ylabel('Score', labelpad=10)
    plt.ylim(0, 1.1)
    
    # Ajout des valeurs sur les barres
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom')
    
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'rapport_complet_1.png'), bbox_inches='tight', dpi=300)
    plt.close()

def plot_training_history(history_path, save_dir):
    """Visualise l'historique d'entraînement"""
    try:
        with open(history_path) as f:
            history = json.load(f)
        
        plt.figure(figsize=(14, 6))
        
        # Courbe d'accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history['train']['acc'], label='Entraînement', linewidth=2)
        plt.plot(history['val']['acc'], label='Validation', linewidth=2)
        plt.title("Évolution de l'Accuracy", pad=15)
        plt.xlabel('Epochs', labelpad=10)
        plt.ylabel('Accuracy', labelpad=10)
        plt.legend()
        plt.grid(linestyle='--', alpha=0.5)
        
        # Courbe de loss
        plt.subplot(1, 2, 2)
        plt.plot(history['train']['loss'], label='Entraînement', linewidth=2)
        plt.plot(history['val']['loss'], label='Validation', linewidth=2)
        plt.title('Évolution de la Loss', pad=15)
        plt.xlabel('Epochs', labelpad=10)
        plt.ylabel('Loss', labelpad=10)
        plt.legend()
        plt.grid(linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'historique_entrainement.png'), dpi=300)
        plt.close()
        
    except Exception as e:
        print(f"\n⚠️ Erreur lors du traitement de l'historique: {str(e)}")

def main(args):
    # Configuration
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # 1. Chargement du modèle
        print("Chargement du modèle...")
        model = load_model(args.model_path, config, device)
        
        # 2. Chargement des données
        print("Chargement des données de test...")
        test_dataset = load_datasets(
            config['data']['data_dir'],
            mean=config['data']['mean'],
            std=config['data']['std']
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=config['data']['num_workers']
        )
        
        # 3. Noms de classes
        class_names = [
            'AmericanFoursquare',
            'Art',
            'Byzantine',
            'Gothic',
            'International'
        ]
        
        # 4. Évaluation
        print("Évaluation en cours...")
        labels, preds, probs = evaluate_model(model, test_loader, device, class_names)
        
        # 5. Génération des rapports visuels
        print("Génération des visualisations...")
        generate_visual_report(labels, preds, class_names, args.output_dir)
        
        # 6. Historique d'entraînement si fourni
        if args.history_path:
            if os.path.exists(args.history_path):
                plot_training_history(args.history_path, args.output_dir)
            else:
                print(f"\n⚠️ Avertissement: Fichier d'historique non trouvé à {args.history_path}")
        
        # 7. Affichage console
        print("\n" + "="*50)
        print("Résultats d'évaluation".center(50))
        print("="*50)
        print("\nClassification Report:")
        print(classification_report(labels, preds, target_names=class_names))
        
        print("\nMétriques Globales:")
        print(f"- Accuracy: {accuracy_score(labels, preds):.4f}")
        print(f"- Precision (moyenne): {precision_score(labels, preds, average='macro'):.4f}")
        print(f"- Recall (moyenne): {recall_score(labels, preds, average='macro'):.4f}")
        print(f"- F1-score (moyenne): {f1_score(labels, preds, average='macro'):.4f}")
        
        print(f"\n✅ Évaluation terminée. Visualisations sauvegardées dans: {args.output_dir}")
    
    except Exception as e:
        print(f"\n❌ Erreur: {str(e)}")
        sys.exit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Évaluation du modèle de classification architecturale')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Chemin vers le modèle pré-entraîné')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Fichier de configuration (défaut: config.yaml)')
    parser.add_argument('--history_path', type=str, default=None,
                       help='Chemin vers l\'historique d\'entraînement (optionnel)')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Dossier de sortie (défaut: evaluation_results)')
    
    args = parser.parse_args()
    main(args)