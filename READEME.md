# Classification d'Architectures

Fine-tuned ResNet50 pretrained model for custom-data to task classify five style

## Structure
- `checkponts/` : Weigth of model
- `evaluation_results/` : result for evaluate model
- `results/` : la partie front du projet

## Utilisation
```bash
python resnet_train.py
python evaluate.py --model_path checkpoints/best_model.pth