"""
Emotion Recognition Training Script - Optimized for Local GPU
RTX A4000 16GB VRAM - Windows-compatible version
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from facenet_pytorch import MTCNN
import timm
import pandas as pd
import numpy as np
from PIL import Image
import cv2
import os
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import time

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Data paths
    FER2013_DIR = Path("fer2013_data")
    OUTPUT_DIR = Path("checkpoints")
    
    # Model settings
    NUM_CLASSES = 7
    IMAGE_SIZE = 224
    DROPOUT = 0.3
    
    # Training settings
    BATCH_SIZE = 128
    NUM_EPOCHS = 25
    LEARNING_RATE = 3e-5
    WEIGHT_DECAY = 0.05
    LABEL_SMOOTHING = 0.1
    
    # Scheduler settings
    T_0 = 10
    T_MULT = 2
    
    # Early stopping
    PATIENCE = 20
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()
config.OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# DATASET CLASS
# ============================================================================
class FER2013Dataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None, mtcnn_detector=None):
        self.data_dir = Path(data_dir) / split
        self.transform = transform
        self.mtcnn_detector = mtcnn_detector
        
        self.emotion_map = {
            'angry': 0, 'disgust': 1, 'fear': 2, 'happy': 3,
            'sad': 4, 'surprise': 5, 'neutral': 6
        }
        self.idx_to_emotion = {v: k for k, v in self.emotion_map.items()}
        
        self.samples = []
        for emotion_name, emotion_idx in self.emotion_map.items():
            emotion_dir = self.data_dir / emotion_name
            if emotion_dir.exists():
                for img_path in emotion_dir.glob('*.jpg'):
                    self.samples.append((str(img_path), emotion_idx))
        
        if not self.samples:
            raise FileNotFoundError(
                f"No images found in {self.data_dir}. "
                f"Please download FER2013 dataset to: {config.FER2013_DIR}"
            )
        
        print(f"  ✓ {split}: {len(self.samples)} images")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((48, 48, 3), dtype=np.uint8)
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply MTCNN if available
        if self.mtcnn_detector is not None:
            img = self.align_face(img)
        else:
            img = cv2.resize(img, (config.IMAGE_SIZE, config.IMAGE_SIZE))
        
        img = Image.fromarray(img)
        
        if self.transform:
            img = self.transform(img)
        
        return img, label
    
    def align_face(self, image_array):
        """Detect and align face using MTCNN"""
        try:
            if len(image_array.shape) == 2:
                image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
            elif len(image_array.shape) == 3 and image_array.shape[2] == 1:
                image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
            
            pil_img = Image.fromarray(image_array)
            face_tensor = self.mtcnn_detector(pil_img)
            
            if face_tensor is not None:
                face_array = face_tensor.permute(1, 2, 0).cpu().numpy()
                face_array = (face_array * 128 + 127.5).astype(np.uint8)
                return face_array
            else:
                return cv2.resize(image_array, (config.IMAGE_SIZE, config.IMAGE_SIZE))
        except:
            return cv2.resize(image_array, (config.IMAGE_SIZE, config.IMAGE_SIZE))

# ============================================================================
# MODEL CLASS
# ============================================================================
class EmotionDeiTModel(nn.Module):
    def __init__(self, num_classes=7, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(
            'deit_base_patch16_224',
            pretrained=True,
            num_classes=0
        )
        
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            feature_dim = features.shape[1]
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training', leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss / (pbar.n + 1):.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })
    
    return running_loss / len(loader), 100. * correct / total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validation', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': f'{running_loss / (pbar.n + 1):.4f}'})
    
    accuracy = accuracy_score(all_labels, all_preds) * 100
    return running_loss / len(loader), accuracy, all_preds, all_labels

# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == '__main__':
    print("="*70)
    print("EMOTION RECOGNITION TRAINING - LOCAL GPU")
    print("="*70)
    print(f"Device: {config.DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Batch Size: {config.BATCH_SIZE}")
    print("="*70)

    # ============================================================================
    # FACE ALIGNMENT WITH MTCNN
    # ============================================================================
    print("\n[1/6] Initializing MTCNN face detector...")
    mtcnn = MTCNN(
        image_size=config.IMAGE_SIZE,
        margin=20,
        keep_all=False,
        post_process=True,
        device=config.DEVICE
    )

    # ============================================================================
    # DATA AUGMENTATION
    # ============================================================================
    print("\n[2/6] Setting up data augmentation...")
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1))
    ])

    val_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("  ✓ Train augmentation: strong (flip, rotation, color, erasing)")
    print("  ✓ Val augmentation: minimal (resize, normalize)")

    # ============================================================================
    # LOAD DATASETS
    # ============================================================================
    print("\n[3/6] Loading FER2013 dataset...")
    train_dataset = FER2013Dataset(
        data_dir=config.FER2013_DIR,
        split='train',
        transform=train_transform,
        mtcnn_detector=mtcnn
    )

    test_dataset = FER2013Dataset(
        data_dir=config.FER2013_DIR,
        split='test',
        transform=val_transform,
        mtcnn_detector=mtcnn
    )

    # Class distribution and weights
    train_labels = [label for _, label in train_dataset.samples]
    class_counts = np.bincount(train_labels)
    print(f"\nClass distribution (Train):")
    for idx, count in enumerate(class_counts):
        print(f"  {train_dataset.idx_to_emotion[idx]:10s}: {count:5d}")

    class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    class_weights = class_weights / class_weights.sum() * len(class_weights)

    # DataLoaders - num_workers=0 for Windows compatibility
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    print(f"\nDataLoader info:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    # ============================================================================
    # BUILD MODEL
    # ============================================================================
    print("\n[4/6] Building DeiT-Base model...")

    model = EmotionDeiTModel(num_classes=config.NUM_CLASSES, dropout=config.DROPOUT)
    model = model.to(config.DEVICE)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"  Total parameters: {total_params:.2f}M")
    print(f"  Trainable parameters: {trainable_params:.2f}M")

    # ============================================================================
    # TRAINING SETUP
    # ============================================================================
    print("\n[5/6] Setting up optimizer and scheduler...")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(config.DEVICE),
        label_smoothing=config.LABEL_SMOOTHING
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        betas=(0.9, 0.999)
    )

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=config.T_0,
        T_mult=config.T_MULT,
        eta_min=1e-6
    )

    print(f"  Optimizer: AdamW")
    print(f"  Initial LR: {config.LEARNING_RATE}")
    print(f"  Weight decay: {config.WEIGHT_DECAY}")
    print(f"  Label smoothing: {config.LABEL_SMOOTHING}")

    # ============================================================================
    # TRAINING LOOP
    # ============================================================================
    print("\n[6/6] Starting training...\n")
    print("="*70)

    best_acc = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
    start_time = time.time()

    try:
        for epoch in range(config.NUM_EPOCHS):
            epoch_start = time.time()
            
            print(f"Epoch {epoch + 1:3d}/{config.NUM_EPOCHS} | LR: {optimizer.param_groups[0]['lr']:.2e}")
            
            # Train
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, config.DEVICE)
            
            # Validate
            val_loss, val_acc, preds, labels = validate(model, test_loader, criterion, config.DEVICE)
            
            # Update scheduler
            scheduler.step()
            
            # Save history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['lr'].append(optimizer.param_groups[0]['lr'])
            
            epoch_time = time.time() - epoch_start
            
            print(f"  Train: Loss={train_loss:.4f} | Acc={train_acc:.2f}%")
            print(f"  Val:   Loss={val_loss:.4f} | Acc={val_acc:.2f}%")
            print(f"  Time: {epoch_time:.1f}s")
            
            # Save best model
            if val_acc > best_acc:
                best_acc = val_acc
                patience_counter = 0
                
                checkpoint_path = config.OUTPUT_DIR / f"best_emotion_model.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_acc': val_acc,
                    'train_acc': train_acc,
                    'emotion_map': train_dataset.emotion_map,
                    'idx_to_emotion': train_dataset.idx_to_emotion,
                }, checkpoint_path)
                print(f"  ✓ Best model saved! Val Acc: {best_acc:.2f}%\n")
            else:
                patience_counter += 1
                print(f"  Patience: {patience_counter}/{config.PATIENCE}\n")
                if patience_counter >= config.PATIENCE:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")

    total_time = time.time() - start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)

    print("\n" + "="*70)
    print(f"Training completed!")
    print(f"Best validation accuracy: {best_acc:.2f}%")
    print(f"Total time: {hours}h {minutes}m")
    print("="*70)

    # ============================================================================
    # EVALUATION
    # ============================================================================
    print("\n[Evaluation] Loading best model...")
    checkpoint = torch.load(config.OUTPUT_DIR / "best_emotion_model.pth")
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded from epoch {checkpoint['epoch']} with val_acc: {checkpoint['val_acc']:.2f}%")

    val_loss, val_acc, all_preds, all_labels = validate(model, test_loader, criterion, config.DEVICE)
    print(f"\nFinal Test Accuracy: {val_acc:.2f}%")

    # Classification report
    emotion_names = [train_dataset.idx_to_emotion[i] for i in range(config.NUM_CLASSES)]
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=emotion_names))

    # ============================================================================
    # SAVE PLOTS
    # ============================================================================
    print("\n[Visualization] Saving plots...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 4))

    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history['train_acc'], label='Train Acc')
    axes[1].plot(history['val_acc'], label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training & Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(history['lr'])
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].set_yscale('log')
    axes[2].grid(True)

    plt.tight_layout()
    history_path = config.OUTPUT_DIR / "training_history.png"
    plt.savefig(history_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {history_path}")
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=emotion_names, yticklabels=emotion_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - Accuracy: {val_acc:.2f}%')
    plt.tight_layout()
    cm_path = config.OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {cm_path}")
    plt.close()

    # ============================================================================
    # EXPORT FOR INFERENCE
    # ============================================================================
    print("\n[Export] Saving inference model...")

    inference_path = config.OUTPUT_DIR / "emotion_deit_inference.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'emotion_map': train_dataset.emotion_map,
        'idx_to_emotion': train_dataset.idx_to_emotion,
        'model_config': {
            'architecture': 'deit_base_patch16_224',
            'num_classes': 7,
            'dropout': config.DROPOUT,
            'input_size': config.IMAGE_SIZE
        },
        'training_info': {
            'best_val_acc': best_acc,
            'final_test_acc': val_acc,
            'dataset': 'FER2013',
            'augmentation': 'strong',
            'face_alignment': 'MTCNN',
            'device': 'RTX A4000'
        }
    }, inference_path)
    print(f"✓ Saved: {inference_path}")

    print("\n" + "="*70)
    print("All done! Model saved to: checkpoints/emotion_deit_inference.pth")
    print("="*70)
