"""
LC25000 Lung & Colon Cancer Classification
==========================================
Model  : EfficientNet-B0 (pretrained on ImageNet, fine-tuned)
Dataset: LC25000 - 5 classes, 25,000 images
Target : ≥ 95% accuracy (typically reaches 98-99%)
GPU    : NVIDIA RTX 3050

Usage:
    python train.py
"""

import os
import sys
import time
import copy
import json
import random
import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, models, transforms
from torchvision.models import EfficientNet_B0_Weights

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
from tqdm import tqdm

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
CFG = {
    # Paths
    "data_dir"      : None,          # set automatically after download
    "output_dir"    : "outputs",

    # Training
    "num_classes"   : 5,
    "batch_size"    : 32,            # safe for RTX 3050 4 GB VRAM
    "num_epochs"    : 20,
    "lr"            : 1e-3,
    "weight_decay"  : 1e-4,
    "label_smooth"  : 0.1,

    # Data splits
    "train_ratio"   : 0.70,
    "val_ratio"     : 0.15,
    "test_ratio"    : 0.15,

    # Misc
    "seed"          : 42,
    "num_workers"   : 4,
    "img_size"      : 224,
    "pin_memory"    : True,

    # Class names (LC25000)
    "class_names"   : [
        "Colon Adenocarcinoma",
        "Benign Colon Tissue",
        "Lung Adenocarcinoma",
        "Lung Squamous Cell Carcinoma",
        "Benign Lung Tissue",
    ],
}

# ─────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────
# Force UTF-8 output on Windows to avoid UnicodeEncodeError
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────
#  DATASET DOWNLOAD (kagglehub)
# ─────────────────────────────────────────────
def download_dataset() -> Path:
    """Download LC25000 dataset via kagglehub and return root path."""
    log.info("Downloading LC25000 dataset from Kaggle …")
    try:
        import kagglehub
        path = kagglehub.dataset_download("andrewmvd/lung-and-colon-cancer-histopathological-images")
        dataset_path = Path(path)
        log.info(f"Dataset downloaded to: {dataset_path}")
        return dataset_path
    except Exception as e:
        log.error(f"Failed to download dataset: {e}")
        log.error(
            "\nManual steps:\n"
            "  1. Go to https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images\n"
            "  2. Download & extract to a folder\n"
            "  3. Set CFG['data_dir'] to that folder path in this script\n"
        )
        sys.exit(1)


def collect_class_dirs(base: Path) -> dict:
    """
    Walk the dataset directory tree and collect ALL leaf directories
    that contain image files. Each leaf dir becomes one class.
    Handles LC25000's nested structure:
      lung_colon_image_set/colon_image_sets/colon_aca/
      lung_colon_image_set/lung_image_sets/lung_aca/  etc.
    Returns: dict {class_name: Path}
    """
    EXTS = {".jpg", ".jpeg", ".png"}
    class_dirs = {}
    for root, dirs, files in os.walk(base):
        imgs = [f for f in files if Path(f).suffix.lower() in EXTS]
        if imgs:  # leaf directory with images
            class_name = Path(root).name
            class_dirs[class_name] = Path(root)
    return class_dirs


class LC25000Dataset(Dataset):
    """
    Custom dataset that loads images from multiple directories
    scattered across a nested folder tree. Each leaf directory
    is treated as one class regardless of nesting depth.
    """
    EXTS = {".jpg", ".jpeg", ".png"}

    def __init__(self, class_dirs: dict, transform=None):
        """
        Args:
            class_dirs: {class_name: Path} from collect_class_dirs()
            transform:  torchvision transform to apply
        """
        self.transform = transform
        self.classes   = sorted(class_dirs.keys())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.samples = []  # list of (path, label_int)
        for class_name in self.classes:
            label = self.class_to_idx[class_name]
            folder = class_dirs[class_name]
            for fpath in sorted(folder.iterdir()):
                if fpath.suffix.lower() in self.EXTS:
                    self.samples.append((fpath, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fpath, label = self.samples[idx]
        img = Image.open(fpath).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ─────────────────────────────────────────────
#  TRANSFORMS
# ─────────────────────────────────────────────
def get_transforms(img_size: int):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_tf, val_tf


# ─────────────────────────────────────────────
#  MODEL
# ─────────────────────────────────────────────
def build_model(num_classes: int, device: torch.device) -> nn.Module:
    """EfficientNet-B0 pretrained on ImageNet, head replaced for 5-class output."""
    log.info("Loading EfficientNet-B0 (pretrained on ImageNet) …")
    model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Freeze backbone for first few epochs (feature extraction phase)
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )

    model = model.to(device)
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Parameters — Total: {total:,}  Trainable: {trainable:,}")
    return model


def unfreeze_backbone(model: nn.Module):
    """Unfreeze all backbone layers for fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Backbone unfrozen. Trainable params: {trainable:,}")


# ─────────────────────────────────────────────
#  TRAINING LOOP
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="  Train", leave=False, ncols=90)
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda"):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += imgs.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.4f}")

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds  = []
    all_labels = []

    for imgs, labels in tqdm(loader, desc="  Eval ", leave=False, ncols=90):
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda"):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        running_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return running_loss / total, correct / total, all_preds, all_labels


# ─────────────────────────────────────────────
#  PLOTS
# ─────────────────────────────────────────────
def plot_history(history: dict, out_dir: Path):
    epochs = range(1, len(history["train_acc"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History — LC25000 EfficientNet-B0", fontsize=14, fontweight="bold")

    # Accuracy
    axes[0].plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=4)
    axes[0].plot(epochs, history["val_acc"],   "r-o", label="Val Acc",   markersize=4)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
    axes[1].plot(epochs, history["val_loss"],   "r-o", label="Val Loss",   markersize=4)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].set_title("Loss"); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = out_dir / "training_history.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved training history plot → {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names, out_dir: Path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Confusion Matrix — LC25000 Test Set", fontsize=14, fontweight="bold")

    short = ["C-Adeno", "C-Benign", "L-Adeno", "L-Squa", "L-Benign"]

    for ax, data, fmt, title in zip(
        axes,
        [cm, cm_norm],
        ["d", ".2f"],
        ["Counts", "Normalised (row)"],
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, ax=ax,
            xticklabels=short, yticklabels=short,
            cmap="Blues", linewidths=0.5, linecolor="grey",
        )
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(title)

    plt.tight_layout()
    save_path = out_dir / "confusion_matrix.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved confusion matrix → {save_path}")


def plot_sample_predictions(model, dataset, class_names, device, out_dir: Path, n=16):
    """Show a grid of sample images with predicted vs true labels."""
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406])
    std  = torch.tensor([0.229, 0.224, 0.225])

    indices = random.sample(range(len(dataset)), n)
    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    fig.suptitle("Sample Predictions — LC25000", fontsize=14, fontweight="bold")

    short = ["C-Adeno", "C-Benign", "L-Adeno", "L-Squa", "L-Benign"]

    for ax, idx in zip(axes.flat, indices):
        img_tensor, label = dataset[idx]
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda"):
                logit = model(img_tensor.unsqueeze(0).to(device))
        pred = logit.argmax(dim=1).item()

        # Denormalize
        img = img_tensor * std[:, None, None] + mean[:, None, None]
        img = img.permute(1, 2, 0).numpy().clip(0, 1)

        ax.imshow(img)
        color = "green" if pred == label else "red"
        ax.set_title(
            f"T: {class_names[label]}\nP: {class_names[pred]}",
            color=color, fontsize=8, fontweight="bold",
        )
        ax.axis("off")

    plt.tight_layout()
    save_path = out_dir / "sample_predictions.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved sample predictions -> {save_path}")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    set_seed(CFG["seed"])

    # ── Device ──────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        log.info(f"GPU: {torch.cuda.get_device_name(0)}")
        log.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        log.warning("CUDA not available - running on CPU (will be slow!)")

    # ── Output dir ──────────────────────────────────────────────────────────
    out_dir = Path(CFG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Dataset ─────────────────────────────────────────────────────────────
    if CFG["data_dir"] is None:
        dataset_base = download_dataset()
        CFG["data_dir"] = str(dataset_base)

    data_root = Path(CFG["data_dir"])
    log.info(f"Using data root: {data_root}")

    train_tf, val_tf = get_transforms(CFG["img_size"])

    # Collect all leaf image dirs (handles LC25000 nested structure correctly)
    class_dirs = collect_class_dirs(data_root)
    log.info(f"Found {len(class_dirs)} classes: {sorted(class_dirs.keys())}")
    if len(class_dirs) < 2:
        log.error("Less than 2 classes found! Check your data_dir path.")
        sys.exit(1)

    # Update num_classes dynamically based on what was found
    CFG["num_classes"] = len(class_dirs)

    # Two dataset objects with different transforms (same underlying files)
    full_train_ds = LC25000Dataset(class_dirs, transform=train_tf)
    full_val_ds   = LC25000Dataset(class_dirs, transform=val_tf)
    class_labels  = full_train_ds.classes
    log.info(f"Total images: {len(full_train_ds)}")
    log.info(f"Class map: {full_train_ds.class_to_idx}")

    # Splits -- same random indices applied to both transform variants
    n_total = len(full_train_ds)
    n_train = int(n_total * CFG["train_ratio"])
    n_val   = int(n_total * CFG["val_ratio"])
    n_test  = n_total - n_train - n_val

    indices       = torch.randperm(n_total, generator=torch.Generator().manual_seed(CFG["seed"])).tolist()
    train_indices = indices[:n_train]
    val_indices   = indices[n_train:n_train + n_val]
    test_indices  = indices[n_train + n_val:]

    from torch.utils.data import Subset
    train_set = Subset(full_train_ds, train_indices)   # augmented
    val_set   = Subset(full_val_ds,   val_indices)     # clean
    test_set  = Subset(full_val_ds,   test_indices)    # clean

    log.info(f"Split -- Train: {n_train}  Val: {n_val}  Test: {n_test}")

    train_loader = DataLoader(
        train_set, batch_size=CFG["batch_size"], shuffle=True,
        num_workers=CFG["num_workers"], pin_memory=CFG["pin_memory"], drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=CFG["batch_size"], shuffle=False,
        num_workers=CFG["num_workers"], pin_memory=CFG["pin_memory"],
    )
    test_loader = DataLoader(
        test_set, batch_size=CFG["batch_size"], shuffle=False,
        num_workers=CFG["num_workers"], pin_memory=CFG["pin_memory"],
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_model(CFG["num_classes"], device)

    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smooth"])
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CFG["lr"], weight_decay=CFG["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=CFG["num_epochs"], eta_min=1e-6)
    scaler    = torch.amp.GradScaler('cuda')

    # ── Training ─────────────────────────────────────────────────────────────
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc  = 0.0
    best_weights  = None
    UNFREEZE_EPOCH = 5   # unfreeze backbone after this many warm-up epochs

    log.info("=" * 60)
    log.info("Starting training …")
    log.info("=" * 60)

    total_start = time.time()

    for epoch in range(1, CFG["num_epochs"] + 1):
        # Unfreeze backbone at epoch UNFREEZE_EPOCH
        if epoch == UNFREEZE_EPOCH + 1:
            unfreeze_backbone(model)
            # Re-create optimizer with lower LR for fine-tuning
            optimizer = optim.AdamW(
                model.parameters(), lr=CFG["lr"] * 0.1,
                weight_decay=CFG["weight_decay"],
            )
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=CFG["num_epochs"] - UNFREEZE_EPOCH,
                eta_min=1e-7,
            )

        epoch_start = time.time()
        log.info(f"\nEpoch [{epoch:02d}/{CFG['num_epochs']}]  LR: {scheduler.get_last_lr()[0]:.2e}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - epoch_start
        log.info(
            f"  Train | loss: {train_loss:.4f}  acc: {train_acc*100:.2f}%  |"
            f"  Val | loss: {val_loss:.4f}  acc: {val_acc*100:.2f}%  |"
            f"  Time: {elapsed:.1f}s"
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, out_dir / "best_model.pth")
            log.info(f"  [BEST] New best val acc: {best_val_acc*100:.2f}% - model saved")

    total_time = time.time() - total_start
    log.info(f"\nTraining complete in {total_time/60:.1f} min")
    log.info(f"Best Val Accuracy: {best_val_acc*100:.2f}%")

    # ── Final evaluation on test set ─────────────────────────────────────────
    log.info("\nLoading best model weights for test evaluation …")
    model.load_state_dict(best_weights)

    test_loss, test_acc, y_pred, y_true = evaluate(model, test_loader, criterion, device)
    log.info(f"\nTest Loss: {test_loss:.4f}  |  Test Accuracy: {test_acc*100:.2f}%")

    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_labels, digits=4)
    log.info(f"\nClassification Report:\n{report}")

    # Save report to file
    report_path = out_dir / "classification_report.txt"
    with open(report_path, "w") as f:
        f.write(f"Test Accuracy: {test_acc*100:.2f}%\n\n")
        f.write(report)
    log.info(f"Report saved → {report_path}")

    # Save history JSON
    history_path = out_dir / "history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # ── Plots ────────────────────────────────────────────────────────────────
    log.info("\nGenerating plots...")
    plot_history(history, out_dir)
    plot_confusion_matrix(y_true, y_pred, class_labels, out_dir)
    plot_sample_predictions(model, test_set, class_labels, device, out_dir)

    log.info(f"\n{'='*60}")
    log.info(f"All outputs saved to: {out_dir.resolve()}")
    log.info(f"{'='*60}")
    log.info("Done! Training complete.")


if __name__ == "__main__":
    main()
