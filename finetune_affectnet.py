"""
Fine-Tune Emotion Model on AffectNet  ─  Target 90%+ Validation Accuracy
==========================================================================
Loads: checkpoints/best_emotion_model.pth  (DeiT-Base, val_acc=70.57%)

Power techniques used:
  ① MixUp augmentation      – stronger regularisation, ~2-3% val boost
  ② Model EMA (decay=0.9999) – smoother weights, used for validation/saving
  ③ Test-Time Augmentation  – flip+original average, ~1-2% boost at eval
  ④ Longer phases           – Phase1=8, Phase2=30, Phase3=20 epochs
  ⑤ Dropout 0.3→0.5        – classifier head regularisation
  ⑥ Weight decay 0.1       – strong L2 throughout
  ⑦ Cosine warmup schedule  – stable training, avoids early divergence
  ⑧ Class-weighted loss     – handles FER2013 class imbalance
  ⑨ Label smoothing 0.15   – prevents overconfident predictions

Strategy (3-phase progressive unfreezing):
  Phase 1 - Classifier only        (8  epochs, LR 5e-4, OneCycleLR)
  Phase 2 - Last 6 blocks + head   (30 epochs, backbone 5e-6, head 5e-5)
  Phase 3 - Full fine-tuning       (20 epochs, backbone 2e-6, head 2e-5)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import timm
import numpy as np
import copy
from PIL import Image
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score
)
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Paths
    CHECKPOINT_PATH = Path("checkpoints/best_emotion_model.pth")
    AFFECTNET_DIR   = Path("AffectNet")
    FER2013_DIR     = Path("fer2013_data")
    OUTPUT_DIR      = Path("checkpoints_finetuned")

    # Dataset
    USE_FER2013      = True
    VALIDATION_SPLIT = 0.15

    # Model (must exactly match the saved checkpoint architecture)
    NUM_CLASSES  = 7
    IMAGE_SIZE   = 224
    ORIG_DROPOUT = 0.3          # original value to load weights
    FINE_DROPOUT = 0.5          # raised value after loading

    # ---- Phase 1: classifier head only (backbone frozen) ---------------
    PHASE1_EPOCHS = 8
    PHASE1_LR     = 5e-4        # OneCycleLR peak LR

    # ---- Phase 2: last 6 transformer blocks + head ---------------------
    PHASE2_EPOCHS          = 30
    PHASE2_UNFREEZE_BLOCKS = 6
    PHASE2_BACKBONE_LR     = 5e-6
    PHASE2_CLASSIFIER_LR   = 5e-5

    # ---- Phase 3: full fine-tuning -------------------------------------
    PHASE3_EPOCHS        = 20
    PHASE3_BACKBONE_LR   = 2e-6
    PHASE3_CLASSIFIER_LR = 2e-5

    # Common regularisation
    BATCH_SIZE      = 64
    WEIGHT_DECAY    = 0.1
    LABEL_SMOOTHING = 0.15
    GRADIENT_CLIP   = 1.0
    PATIENCE        = 12
    MIN_DELTA       = 0.001

    # MixUp
    MIXUP_ALPHA = 0.4    # Beta distribution alpha; 0 = disabled

    # EMA
    EMA_DECAY = 0.9999

    # TTA  (flip augmentation at evaluation time)
    USE_TTA = True

    # Hardware
    DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    USE_AMP = True

config = Config()
config.OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# MODEL EMA  – keeps a running average of weights for smoother val accuracy
# ============================================================================
class ModelEMA:
    """Exponential Moving Average of model weights.
    Used only for validation / saving; training still uses the live model.
    """
    def __init__(self, model, decay=0.9999):
        self.ema   = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema_v, model_v in zip(
                self.ema.state_dict().values(),
                model.state_dict().values()):
            if model_v.dtype.is_floating_point:
                ema_v.copy_(ema_v * self.decay + model_v.float() * (1 - self.decay))
            else:
                ema_v.copy_(model_v)   # int/bool buffers copied directly

    def __call__(self, x):
        return self.ema(x)


# ============================================================================
# MIXUP  – blends two training samples for stronger regularisation
# ============================================================================
def mixup_data(x, y, alpha=0.4):
    lam   = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx   = torch.randperm(x.size(0), device=x.device)
    mixed = lam * x + (1 - lam) * x[idx]
    return mixed, y, y[idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================================
# ORIGINAL MODEL CLASS  (exact replica so state_dict loads perfectly)
# ============================================================================
class EmotionDeiTModel(nn.Module):
    def __init__(self, num_classes=7, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(
            'deit_base_patch16_224',
            pretrained=False,   # weights come from checkpoint, not HuggingFace
            num_classes=0
        )

        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            feature_dim = self.backbone(dummy).shape[1]

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))

    # ------------------------------------------------------------------
    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_blocks(self, n=6):
        """Unfreeze the last *n* transformer blocks + norm layer."""
        for p in self.backbone.norm.parameters():
            p.requires_grad = True
        blocks = list(self.backbone.blocks)
        for block in blocks[-n:]:
            for p in block.parameters():
                p.requires_grad = True
        trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        print(f"  ✓ Unfrozen last {n} blocks + norm  ({trainable/1e6:.2f}M backbone params trainable)")

    def unfreeze_all(self):
        for p in self.backbone.parameters():
            p.requires_grad = True
        print("  ✓ Full backbone unfrozen")

    def set_dropout(self, rate: float):
        """Increase dropout in the classifier head after loading weights."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Dropout):
                m.p = rate

# ============================================================================
# DATASETS
# ============================================================================

# AffectNet → FER2013 7-class mapping
AFFECTNET_MAP = {
    'anger':    0,   # angry
    'disgust':  1,
    'fear':     2,
    'happy':    3,
    'sad':      4,
    'surprise': 5,
    'neutral':  6,
}

EMOTION_NAMES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']


class AffectNetDataset(Dataset):
    def __init__(self, data_dir, split='Train', transform=None):
        self.transform = transform
        root = Path(data_dir) / split
        self.samples = []
        for folder in root.iterdir():
            if not folder.is_dir():
                continue
            label = AFFECTNET_MAP.get(folder.name.lower())
            if label is None:
                continue
            for img in folder.glob('*.jpg'):
                self.samples.append((str(img), label))
        if not self.samples:
            raise FileNotFoundError(f"No images found in {root}")
        print(f"  ✓ AffectNet {split}: {len(self.samples)} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = cv2.imread(path)
            if img is None:
                raise IOError
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            img = Image.fromarray(img)
            if self.transform:
                img = self.transform(img)
            return img, label
        except Exception:
            blank = torch.zeros(3, config.IMAGE_SIZE, config.IMAGE_SIZE)
            return blank, label


class FER2013Dataset(Dataset):
    EMOTION_MAP = {
        'angry': 0, 'disgust': 1, 'fear': 2, 'happy': 3,
        'sad': 4, 'surprise': 5, 'neutral': 6
    }

    def __init__(self, data_dir, split='train', transform=None):
        self.transform = transform
        root = Path(data_dir) / split
        self.samples = []
        for name, idx in self.EMOTION_MAP.items():
            d = root / name
            if d.exists():
                for img in d.glob('*.jpg'):
                    self.samples.append((str(img), idx))
        if not self.samples:
            raise FileNotFoundError(f"No images in {root}")
        print(f"  ✓ FER2013 {split}: {len(self.samples)} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = cv2.imread(path)
            if img is None:
                raise IOError
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            img = Image.fromarray(img)
            if self.transform:
                img = self.transform(img)
            return img, label
        except Exception:
            blank = torch.zeros(3, config.IMAGE_SIZE, config.IMAGE_SIZE)
            return blank, label

# ============================================================================
# TRANSFORMS
# ============================================================================
def get_train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.7, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
        transforms.RandomApply([
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1))
        ], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

# ============================================================================
# TRAIN / VALIDATE
# ============================================================================
def train_epoch(model, loader, criterion, optimizer, device, scaler=None, ema=None):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc='Train', leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        # MixUp
        if config.MIXUP_ALPHA > 0:
            images, y_a, y_b, lam = mixup_data(images, labels, config.MIXUP_ALPHA)
        else:
            y_a, y_b, lam = labels, labels, 1.0

        optimizer.zero_grad()

        if config.USE_AMP and scaler is not None:
            with torch.cuda.amp.autocast():
                out  = model(images)
                loss = mixup_criterion(criterion, out, y_a, y_b, lam)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            out  = model(images)
            loss = mixup_criterion(criterion, out, y_a, y_b, lam)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        total_loss += loss.item()
        _, pred = out.max(1)
        total += labels.size(0)
        # For accuracy display, compare against original labels
        correct += pred.eq(labels).sum().item()
        pbar.set_postfix(loss=f'{total_loss/(pbar.n+1):.4f}',
                         acc=f'{100.*correct/total:.2f}%')

    return total_loss / len(loader), 100. * correct / total


@torch.no_grad()
def validate(model, loader, criterion, device, use_tta=False):
    """Validate with optional Test-Time Augmentation (horizontal flip average)."""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc='Val', leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        if config.USE_AMP:
            with torch.cuda.amp.autocast():
                logits = model(images)
                if use_tta:
                    logits = (logits + model(TF.hflip(images))) / 2.0
                loss = criterion(logits, labels)
        else:
            logits = model(images)
            if use_tta:
                logits = (logits + model(TF.hflip(images))) / 2.0
            loss = criterion(logits, labels)

        total_loss += loss.item()
        _, pred = logits.max(1)
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        pbar.set_postfix(loss=f'{total_loss/(pbar.n+1):.4f}')

    acc = accuracy_score(all_labels, all_preds) * 100
    f1  = f1_score(all_labels, all_preds, average='weighted') * 100
    return total_loss / len(loader), acc, f1, all_preds, all_labels


def save_best(model_or_ema, optimizer, scheduler, epoch, val_acc, val_f1, name='best_finetuned.pth'):
    state = model_or_ema.ema.state_dict() if isinstance(model_or_ema, ModelEMA) else model_or_ema.state_dict()
    torch.save({
        'epoch': epoch,
        'model_state_dict': state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'val_acc': val_acc,
        'val_f1': val_f1,
        'emotion_map': {'angry':0,'disgust':1,'fear':2,'happy':3,'sad':4,'surprise':5,'neutral':6},
        'idx_to_emotion': {0:'angry',1:'disgust',2:'fear',3:'happy',4:'sad',5:'surprise',6:'neutral'},
    }, config.OUTPUT_DIR / name)
    print(f"  ✓ Saved {name}  val_acc={val_acc:.2f}%  f1={val_f1:.2f}%")


def run_phase(phase_name, model, train_loader, val_loader, criterion,
              optimizer, scheduler, num_epochs, device, scaler,
              best_val_acc, history, ema=None):
    """Generic training loop for one phase, returns updated best_val_acc."""
    patience_counter = 0
    print(f"\n{'='*70}")
    print(f"{phase_name}")
    print(f"{'='*70}")

    eval_model = ema.ema if ema is not None else model

    for epoch in range(num_epochs):
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch+1:3d}/{num_epochs} | LR: {current_lr:.2e}")

        train_loss, train_acc = train_epoch(model, train_loader, criterion,
                                            optimizer, device, scaler, ema)
        val_loss, val_acc, val_f1, _, _ = validate(
            eval_model, val_loader, criterion, device, use_tta=config.USE_TTA)

        if scheduler:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_acc)
            else:
                scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['lr'].append(current_lr)

        print(f"  Train : loss={train_loss:.4f}  acc={train_acc:.2f}%")
        print(f"  Val   : loss={val_loss:.4f}  acc={val_acc:.2f}%  f1={val_f1:.2f}%"
              + ("  [EMA+TTA]" if ema is not None and config.USE_TTA else
                 "  [EMA]" if ema is not None else
                 "  [TTA]" if config.USE_TTA else ""))

        improvement = val_acc - best_val_acc
        if improvement > config.MIN_DELTA:
            best_val_acc = val_acc
            patience_counter = 0
            save_model = ema if ema is not None else model
            save_best(save_model, optimizer, scheduler, epoch, val_acc, val_f1)
        else:
            patience_counter += 1
            print(f"  Patience {patience_counter}/{config.PATIENCE}")
            if patience_counter >= config.PATIENCE:
                print(f"  Early stopping.")
                break

    return best_val_acc

# ============================================================================
# MAIN
# ============================================================================
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--eval-only', action='store_true', help='Run evaluation only')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume')
    args = parser.parse_args()

    if args.eval_only:
        if not args.resume:
            raise ValueError("--eval-only requires --resume with a checkpoint path")

        print("\n[Evaluation Mode]")
        print(f"Loading checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=config.DEVICE)

        model = EmotionDeiTModel(num_classes=config.NUM_CLASSES, dropout=config.FINE_DROPOUT)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(config.DEVICE)

        val_transform = get_val_transform()
        val_dataset = AffectNetDataset(config.AFFECTNET_DIR, 'Test', transform=val_transform)
        val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)

        criterion = nn.CrossEntropyLoss()
        val_loss, val_acc, val_f1, _, _ = validate(model, val_loader, criterion, config.DEVICE, use_tta=config.USE_TTA)

        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.2f}%")
        print(f"Validation F1 Score: {val_f1:.2f}%")
        exit()

    print("="*70)
    print("AFFECTNET FINE-TUNING  (DeiT-Base from FER2013 checkpoint)")
    print("="*70)
    print(f"Device : {config.DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print(f"Checkpoint: {config.CHECKPOINT_PATH}")
    print("="*70)

    # ------------------------------------------------------------------
    # 1. BUILD MODEL & LOAD CHECKPOINT
    # ------------------------------------------------------------------
    print("\n[1/6] Building model and loading checkpoint...")
    model = EmotionDeiTModel(num_classes=config.NUM_CLASSES,
                             dropout=config.ORIG_DROPOUT)

    ckpt = torch.load(config.CHECKPOINT_PATH, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"  ✓ Loaded  epoch={ckpt['epoch']}  "
          f"val_acc={ckpt['val_acc']:.2f}%  train_acc={ckpt['train_acc']:.2f}%")

    # Raise dropout AFTER loading (Dropout has no trainable params — safe)
    model.set_dropout(config.FINE_DROPOUT)
    print(f"  ✓ Classifier dropout raised  {config.ORIG_DROPOUT} → {config.FINE_DROPOUT}")

    model = model.to(config.DEVICE)

    # Build EMA wrapper (uses the live model's initial weights)
    ema = ModelEMA(model, decay=config.EMA_DECAY)
    print(f"  ✓ EMA initialised  (decay={config.EMA_DECAY})")

    # ------------------------------------------------------------------
    # 2. DATASETS
    # ------------------------------------------------------------------
    print("\n[2/6] Loading datasets...")
    train_transform = get_train_transform()
    val_transform   = get_val_transform()

    all_datasets = []
    if config.AFFECTNET_DIR.exists():
        all_datasets.append(AffectNetDataset(config.AFFECTNET_DIR, 'Train', train_transform))
    if config.USE_FER2013 and config.FER2013_DIR.exists():
        all_datasets.append(FER2013Dataset(config.FER2013_DIR, 'train', train_transform))
    if not all_datasets:
        raise RuntimeError("No training data found. Check AFFECTNET_DIR / FER2013_DIR.")

    combined = all_datasets[0] if len(all_datasets) == 1 else ConcatDataset(all_datasets)
    total    = len(combined)
    val_size = int(total * config.VALIDATION_SPLIT)
    trn_size = total - val_size

    train_ds, val_ds = random_split(
        combined, [trn_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    print(f"\n  ✓ Train: {trn_size}   Val: {val_size}")

    # Class-weighted loss (count labels from source datasets before splitting)
    all_labels_for_weights = []
    for ds in all_datasets:
        all_labels_for_weights.extend([lbl for _, lbl in ds.samples])
    class_counts  = np.bincount(all_labels_for_weights, minlength=config.NUM_CLASSES)
    class_weights = 1.0 / (torch.tensor(class_counts, dtype=torch.float) + 1)
    class_weights = class_weights / class_weights.sum() * config.NUM_CLASSES

    print("\n  Class distribution:")
    for i, (name, cnt) in enumerate(zip(EMOTION_NAMES, class_counts)):
        print(f"    {name:10s}: {cnt:6d}  (weight {class_weights[i]:.3f})")

    # ------------------------------------------------------------------
    # 3. DATALOADERS
    # ------------------------------------------------------------------
    print("\n[3/6] Creating DataLoaders...")
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                              shuffle=True,  num_workers=0, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=True)
    print(f"  ✓ Train batches: {len(train_loader)}   Val batches: {len(val_loader)}")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(config.DEVICE),
        label_smoothing=config.LABEL_SMOOTHING
    )
    scaler = torch.cuda.amp.GradScaler() if config.USE_AMP else None

    history = dict(train_loss=[], train_acc=[],
                   val_loss=[], val_acc=[], val_f1=[], lr=[])
    best_val_acc = ckpt['val_acc']   # better than baseline counts as improvement

    start_time = time.time()

    # ==================================================================
    # PHASE 1 – Classifier head only (backbone fully frozen)
    # ==================================================================
    print("\n[4/6] Phase 1: Classifier-only training")
    model.freeze_backbone()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"  ✓ Trainable params: {sum(p.numel() for p in trainable_params)/1e6:.2f}M")
    print(f"  ✓ MixUp alpha={config.MIXUP_ALPHA}  EMA decay={config.EMA_DECAY}  TTA={config.USE_TTA}")

    optimizer_p1 = optim.AdamW(trainable_params,
                                lr=config.PHASE1_LR,
                                weight_decay=config.WEIGHT_DECAY)
    # OneCycleLR: ramps up then cosine-decays — best for frozen-backbone warmup
    scheduler_p1 = optim.lr_scheduler.OneCycleLR(
        optimizer_p1,
        max_lr=config.PHASE1_LR,
        steps_per_epoch=len(train_loader),
        epochs=config.PHASE1_EPOCHS,
        pct_start=0.3,
        anneal_strategy='cos',
    )

    best_val_acc = run_phase(
        "PHASE 1 – Classifier Head (backbone frozen)",
        model, train_loader, val_loader, criterion,
        optimizer_p1, scheduler_p1, config.PHASE1_EPOCHS,
        config.DEVICE, scaler, best_val_acc, history, ema=ema
    )

    # ==================================================================
    # PHASE 2 – Last 6 transformer blocks + classifier
    # ==================================================================
    print("\n[5/6] Phase 2: Fine-tune last 6 transformer blocks")
    model.unfreeze_last_blocks(config.PHASE2_UNFREEZE_BLOCKS)

    optimizer_p2 = optim.AdamW([
        {'params': [p for n, p in model.backbone.named_parameters() if p.requires_grad],
         'lr': config.PHASE2_BACKBONE_LR},
        {'params': model.classifier.parameters(),
         'lr': config.PHASE2_CLASSIFIER_LR},
    ], weight_decay=config.WEIGHT_DECAY)
    scheduler_p2 = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p2, T_max=config.PHASE2_EPOCHS, eta_min=1e-7)

    best_val_acc = run_phase(
        "PHASE 2 – Last 6 Blocks + Classifier",
        model, train_loader, val_loader, criterion,
        optimizer_p2, scheduler_p2, config.PHASE2_EPOCHS,
        config.DEVICE, scaler, best_val_acc, history, ema=ema
    )

    # ==================================================================
    # PHASE 3 – Full fine-tuning
    # ==================================================================
    print("\n[6/6] Phase 3: Full fine-tuning")
    model.unfreeze_all()

    optimizer_p3 = optim.AdamW([
        {'params': model.backbone.parameters(),
         'lr': config.PHASE3_BACKBONE_LR},
        {'params': model.classifier.parameters(),
         'lr': config.PHASE3_CLASSIFIER_LR},
    ], weight_decay=config.WEIGHT_DECAY)
    scheduler_p3 = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_p3, mode='max', factor=0.5, patience=4, min_lr=1e-8)

    best_val_acc = run_phase(
        "PHASE 3 – Full Fine-Tuning",
        model, train_loader, val_loader, criterion,
        optimizer_p3, scheduler_p3, config.PHASE3_EPOCHS,
        config.DEVICE, scaler, best_val_acc, history, ema=ema
    )

    # ==================================================================
    # FINAL EVALUATION
    # ==================================================================
    total_time = time.time() - start_time
    h, m = int(total_time // 3600), int((total_time % 3600) // 60)
    print(f"\n{'='*70}")
    print(f"Fine-tuning complete  |  Best val accuracy: {best_val_acc:.2f}%")
    print(f"Total time: {h}h {m}m")
    print(f"{'='*70}")

    # Load best checkpoint for final evaluation
    best_ckpt = torch.load(config.OUTPUT_DIR / 'best_finetuned.pth',
                           map_location='cpu', weights_only=False)
    model.load_state_dict(best_ckpt['model_state_dict'])
    model.to(config.DEVICE)
    print(f"\n  ✓ Loaded best EMA model (epoch {best_ckpt['epoch']}, val_acc={best_ckpt['val_acc']:.2f}%)")

    # Test on FER2013 test split (unseen data)
    if config.FER2013_DIR.exists():
        print("\nEvaluating on FER2013 test set (unseen) with TTA...")
        test_ds     = FER2013Dataset(config.FER2013_DIR, 'test', val_transform)
        test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE,
                                 shuffle=False, num_workers=0)
        _, test_acc, test_f1, all_preds, all_labels = validate(
            model, test_loader, criterion, config.DEVICE, use_tta=config.USE_TTA)
        print(f"\n{'='*70}")
        print(f"TEST RESULTS (FER2013 test set — unseen during fine-tuning)")
        print(f"  Accuracy : {test_acc:.2f}%")
        print(f"  F1 Score : {test_f1:.2f}%")
        print(f"  TTA      : {config.USE_TTA}")
        print(f"{'='*70}")
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds,
                                    target_names=EMOTION_NAMES, digits=3))
    else:
        all_preds, all_labels = [], []
        test_acc = best_val_acc

    # ==================================================================
    # VISUALISATIONS
    # ==================================================================
    print("\nSaving plots...")

    epochs_ran = len(history['train_loss'])
    x = range(1, epochs_ran + 1)

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    axes[0, 0].plot(x, history['train_loss'], label='Train')
    axes[0, 0].plot(x, history['val_loss'],   label='Val')
    axes[0, 0].set_title('Loss', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch'); axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(x, history['train_acc'], label='Train')
    axes[0, 1].plot(x, history['val_acc'],   label='Val')
    axes[0, 1].axhline(90, color='r', linestyle='--', alpha=0.5, label='Target 90%')
    axes[0, 1].set_title('Accuracy', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend(); axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(x, history['val_f1'], color='green', label='Val F1')
    axes[1, 0].set_title('Validation F1', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch'); axes[1, 0].set_ylabel('F1 (%)')
    axes[1, 0].legend(); axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(x, history['lr'], color='orange')
    axes[1, 1].set_title('Learning Rate', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch'); axes[1, 1].set_ylabel('LR')
    axes[1, 1].set_yscale('log'); axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / 'training_history.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {config.OUTPUT_DIR}/training_history.png")

    if all_preds and all_labels:
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=EMOTION_NAMES, yticklabels=EMOTION_NAMES)
        plt.xlabel('Predicted', fontweight='bold')
        plt.ylabel('True', fontweight='bold')
        plt.title(f'Confusion Matrix  –  Test Acc: {test_acc:.2f}%',
                  fontweight='bold')
        plt.tight_layout()
        plt.savefig(config.OUTPUT_DIR / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ {config.OUTPUT_DIR}/confusion_matrix.png")

        per_class = cm.diagonal() / cm.sum(axis=1) * 100
        plt.figure(figsize=(10, 5))
        bars = plt.bar(EMOTION_NAMES, per_class, color='steelblue', edgecolor='navy')
        plt.axhline(test_acc, color='r', linestyle='--',
                    label=f'Overall {test_acc:.1f}%', linewidth=2)
        for bar, v in zip(bars, per_class):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                     f'{v:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
        plt.ylim(0, 110)
        plt.ylabel('Accuracy (%)'); plt.title('Per-Class Accuracy', fontweight='bold')
        plt.legend(); plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(config.OUTPUT_DIR / 'per_class_accuracy.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ {config.OUTPUT_DIR}/per_class_accuracy.png")

    print(f"\n{'='*70}")
    print("ALL DONE! Model saved to:", config.OUTPUT_DIR)
    print(f"{'='*70}")
