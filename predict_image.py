"""Run one image through the trained DINOv2 + LoRA classifier.

Usage:
  .\.venv\Scripts\python.exe predict_image.py path\to\image.jpg
  .\.venv\Scripts\python.exe predict_image.py path\to\image.jpg --heatmap out.png
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from train_dinolizer import (
    BACKBONE_ID,
    CLASS_NAMES,
    DEVICE,
    IMG_SIZE,
    PATCH_GRID,
    DinoLizerLoRA,
    USE_BF16,
)


def main():
    parser = argparse.ArgumentParser(description="Classify a real, inpainted, or fully AI-generated image.")
    parser.add_argument("image", type=Path, help="Path to an image file")
    parser.add_argument("--checkpoint", type=Path, default=Path("dinolizer_lora_rtx4050.pt"))
    parser.add_argument("--heatmap", type=Path, help="Optional path to save patch-score overlay PNG")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}. Run from the project folder or pass --checkpoint.")

    device = torch.device(DEVICE)
    if device.type != "cuda":
        raise RuntimeError("CUDA is unavailable; refusing CPU inference for this GPU-configured model.")

    model = DinoLizerLoRA(backbone_id=BACKBONE_ID).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    original = Image.open(args.image).convert("RGB")
    x = tf(original).unsqueeze(0).to(device)

    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
            class_logits, patch_logits = model(x)
        probabilities = F.softmax(class_logits.float(), dim=-1)[0].cpu().numpy()
        patch_scores = torch.sigmoid(patch_logits.float())[0].cpu().numpy()

    predicted = int(probabilities.argmax())
    print(f"Device: {torch.cuda.get_device_name(0)} | bf16: {USE_BF16}")
    print(f"Prediction: {CLASS_NAMES[predicted]} ({probabilities[predicted] * 100:.2f}%)")
    print("Class probabilities:")
    for name, prob in zip(CLASS_NAMES, probabilities):
        print(f"  {name}: {prob * 100:.2f}%")
    print("Note: probabilities are model scores, not calibrated guarantees.")

    if args.heatmap:
        from matplotlib import pyplot as plt

        heat = np.asarray(
            Image.fromarray(np.uint8(np.clip(patch_scores, 0, 1) * 255)).resize(
                (IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0
        display = original.resize((IMG_SIZE, IMG_SIZE))
        fig, ax = plt.subplots(figsize=(6, 6), dpi=160)
        ax.imshow(display)
        overlay = ax.imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.set_title(f"Patch score overlay — {CLASS_NAMES[predicted]}")
        ax.axis("off")
        fig.colorbar(overlay, ax=ax, fraction=0.046, pad=0.04, label="Patch score")
        fig.tight_layout()
        args.heatmap.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.heatmap, bbox_inches="tight")
        plt.close(fig)
        print(f"Heatmap saved: {args.heatmap}")


if __name__ == "__main__":
    main()
