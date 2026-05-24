"""
LC25000 — Inference / Prediction Script
========================================
Run this after training to predict on new images.

Usage:
    python predict.py --image path/to/image.jpg
    python predict.py --folder path/to/image_folder/
"""

import argparse
import sys

# Force UTF-8 output on Windows to avoid UnicodeEncodeError on block chars
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import EfficientNet_B0_Weights
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ─────────────────────────────────────────────
CLASS_NAMES = [
    "Colon Adenocarcinoma",
    "Benign Colon Tissue",
    "Lung Adenocarcinoma",
    "Lung Squamous Cell Carcinoma",
    "Benign Lung Tissue",
]
MODEL_PATH = "outputs/best_model.pth"
IMG_SIZE   = 224


def load_model(model_path: str, device: torch.device) -> nn.Module:
    model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, len(CLASS_NAMES)),
    )
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def get_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def predict_image(model, img_path: Path, device: torch.device, tf):
    img = Image.open(img_path).convert("RGB")
    tensor = tf(img).unsqueeze(0).to(device)
    with torch.amp.autocast(device_type=device.type):
        logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
    pred_idx = probs.argmax()
    return {
        "image"       : img,
        "predicted"   : CLASS_NAMES[pred_idx],
        "confidence"  : float(probs[pred_idx]),
        "probabilities": {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)},
    }


def visualise_result(result: dict, save_path: Path = None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("LC25000 Prediction", fontsize=14, fontweight="bold")

    # Image
    axes[0].imshow(result["image"])
    axes[0].axis("off")
    color = "green" if "Benign" in result["predicted"] else "red"
    axes[0].set_title(
        f"Predicted: {result['predicted']}\nConfidence: {result['confidence']*100:.1f}%",
        color=color, fontsize=11, fontweight="bold",
    )

    # Bar chart
    probs = result["probabilities"]
    short = ["C-Adeno", "C-Benign", "L-Adeno", "L-Squa", "L-Benign"]
    colors = ["#E74C3C" if "Adenocarcinoma" in k or "Squamous" in k else "#2ECC71"
              for k in probs.keys()]
    bars = axes[1].barh(short, list(probs.values()), color=colors, edgecolor="white", height=0.6)
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Probability")
    axes[1].set_title("Class Probabilities")
    for bar, val in zip(bars, probs.values()):
        axes[1].text(min(val + 0.01, 0.95), bar.get_y() + bar.get_height() / 2,
                     f"{val*100:.1f}%", va="center", fontsize=10)

    patches = [
        mpatches.Patch(color="#E74C3C", label="Malignant"),
        mpatches.Patch(color="#2ECC71", label="Benign"),
    ]
    axes[1].legend(handles=patches, loc="lower right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")
    else:
        plt.show()
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="LC25000 Inference")
    parser.add_argument("--image",  type=str, help="Path to a single image")
    parser.add_argument("--folder", type=str, help="Path to a folder of images")
    parser.add_argument("--model",  type=str, default=MODEL_PATH, help="Path to best_model.pth")
    parser.add_argument("--save",   action="store_true", help="Save result plots instead of showing")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not Path(args.model).exists():
        print(f"[ERROR] Model not found at {args.model}. Run train.py first.")
        sys.exit(1)

    model = load_model(args.model, device)
    tf    = get_transform()

    img_paths = []
    if args.image:
        img_paths = [Path(args.image)]
    elif args.folder:
        folder = Path(args.folder)
        img_paths = list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) + list(folder.glob("*.png"))
    else:
        parser.print_help()
        sys.exit(0)

    for img_path in img_paths:
        result = predict_image(model, img_path, device, tf)
        print(f"\n{'='*50}")
        print(f"Image     : {img_path.name}")
        print(f"Predicted : {result['predicted']}")
        print(f"Confidence: {result['confidence']*100:.2f}%")
        print("Probabilities:")
        for cls, prob in result["probabilities"].items():
            bar = "█" * int(prob * 30)
            print(f"  {cls:<35} {prob*100:5.1f}%  {bar}")

        save_path = Path("outputs") / f"pred_{img_path.stem}.png" if args.save else None
        visualise_result(result, save_path)


if __name__ == "__main__":
    main()
