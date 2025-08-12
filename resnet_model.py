import torch
import torch.nn as nn
import torchvision.models as models
from torchsummary import summary

class OptimizedResNetArch(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        # 1. Chargement du backbone pré-entraîné
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        
        # 2. Gel stratégique initial (Tout gelé sauf FC)
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # 3. Tête de classification adaptative améliorée
        in_features = self.backbone.fc.in_features
        self.backbone.fc = self._build_adaptive_head(in_features, num_classes)
        
        # 4. Initialisation contrôlée
        self._initialize_head()

    def _build_adaptive_head(self, in_features, num_classes):
        """Construction progressive de la tête avec plus de couches et de régularisation"""
        return nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    def _initialize_head(self):
        """Initialisation spécifique pour fine-tuning avec Kaiming"""
        for m in self.backbone.fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.backbone(x)

    def unfreeze_layers(self, current_epoch):
        """Dégel progressif plus agressif basé sur l'epoch"""
        if current_epoch == 10:  
            for name, param in self.backbone.named_parameters():
                if 'layer4' in name:
                    param.requires_grad = True
        elif current_epoch == 20:
            for name, param in self.backbone.named_parameters():
                if 'layer3' in name or 'layer4' in name:
                    param.requires_grad = True
        elif current_epoch == 30:
            for name, param in self.backbone.named_parameters():
                if 'layer2' in name or 'layer3' in name or 'layer4' in name:
                    param.requires_grad = True

    def summary(self, input_size=(3, 224, 224)):
        """Affiche un résumé détaillé de l'architecture du modèle"""
        device = next(self.parameters()).device
        summary(self, input_size=input_size, device=device.type)

if __name__ == '__main__':
    model = OptimizedResNetArch(num_classes=5)
    print("Modèle ResNet50 optimisé (RGB) créé:")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nParamètres totaux: {total_params:,}")
    print(f"Paramètres entraînables: {trainable_params:,}")
    print(f"Ratio entraînable: {trainable_params/total_params:.1%}")

    print("\nDétail de l'architecture:")
    model.summary()