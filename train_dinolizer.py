"""
MUST-CTF 2026 · DinoLizer-style DINOv2 + LoRA 3-Class & 16x16 Patch Tampering Detector
Tuned for: Windows 11 + NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, Ada Lovelace bf16)

Setup (run once in PowerShell / Anaconda):
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    pip install transformers peft datasets scikit-learn matplotlib pillow tqdm
Run:
    python train_dinolizer_rtx4050.py
"""

import json
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoModel
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from tqdm import tqdm

# ---------------------- RTX 4050 (6 GB VRAM) Config ----------------------
SEED = 42
BACKBONE_ID = "facebook/dinov2-with-registers-base"  # patch_size=14, 4 register tokens -> 16x16 = 256 patches
IMG_SIZE = 224
PATCH_SIZE = 14
PATCH_GRID = IMG_SIZE // PATCH_SIZE  # 16
NUM_REGISTERS = 4
BATCH_SIZE = 16       # ~2.8 GB VRAM in bf16 on RTX 4050
EPOCHS = 15
LR = 3e-4
LAMBDA_PATCH = 1.0
MAX_PER_CLASS = 500
MAX_SAMPLES_PER_CLASS = MAX_PER_CLASS
CLASS_NAMES = ["Real", "Masked/Inpainted", "Full AI"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()


def load_three_class_samples():
    """Load balanced real, inpainted, and fully generated images from the verified HF schemas."""
    from datasets import load_dataset

    real_samples, fake_samples, masked_samples = [], [], []
    print("Loading ComplexDataLab/OpenFakeTiny (core) and nebula/CocoGlide...")
    fake_ds = load_dataset("ComplexDataLab/OpenFakeTiny", "core", split="train", streaming=True)
    for row in fake_ds:
        label = str(row["label"]).strip().lower()
        if label == "real" and len(real_samples) < MAX_PER_CLASS:
            real_samples.append(row["image"].convert("RGB"))
        elif label == "fake" and len(fake_samples) < MAX_PER_CLASS:
            fake_samples.append(row["image"].convert("RGB"))
        if len(real_samples) >= MAX_PER_CLASS and len(fake_samples) >= MAX_PER_CLASS:
            break

    glide_ds = load_dataset("nebula/CocoGlide", split="glide", streaming=True)
    for row in glide_ds:
        if len(masked_samples) >= MAX_PER_CLASS:
            break
        # Verified label is int32 1; mask is a grayscale image, 0=unmodified, >0=inpainted.
        image = row["image"].convert("RGB")
        mask = row["mask"].convert("L").resize((PATCH_GRID, PATCH_GRID), Image.Resampling.NEAREST)
        patch_mask = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)
        if patch_mask.any():
            masked_samples.append((image, 1, patch_mask))

    if min(len(real_samples), len(masked_samples), len(fake_samples)) < MAX_PER_CLASS:
        raise RuntimeError(f"Insufficient class samples (real={len(real_samples)}, masked={len(masked_samples)}, full_ai={len(fake_samples)}); need {MAX_PER_CLASS} each")

    samples = []
    zeros = np.zeros((PATCH_GRID, PATCH_GRID), dtype=np.float32)
    ones = np.ones((PATCH_GRID, PATCH_GRID), dtype=np.float32)
    samples.extend((im, 0, zeros.copy()) for im in real_samples)
    samples.extend(masked_samples)
    samples.extend((im, 2, ones.copy()) for im in fake_samples)
    random.shuffle(samples)
    return samples


def make_masked_pair(real_img: Image.Image, fake_img: Image.Image):
    """Randomly splices an AI-generated patch region into a real image with feathered edges + exact 16x16 mask."""
    r = real_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    f = fake_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    gw = random.randint(4, 10)
    gh = random.randint(4, 10)
    gx = random.randint(0, PATCH_GRID - gw)
    gy = random.randint(0, PATCH_GRID - gh)

    patch_mask = np.zeros((PATCH_GRID, PATCH_GRID), dtype=np.float32)
    patch_mask[gy:gy + gh, gx:gx + gw] = 1.0

    px0, py0 = gx * PATCH_SIZE, gy * PATCH_SIZE
    px1, py1 = (gx + gw) * PATCH_SIZE, (gy + gh) * PATCH_SIZE
    blend = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    ImageDraw.Draw(blend).rectangle([px0, py0, px1, py1], fill=255)
    blend = blend.filter(ImageFilter.GaussianBlur(radius=3))
    composite = Image.composite(f, r, blend)
    return composite, patch_mask


class ThreeClassPatchDataset(Dataset):
    def __init__(self, samples, tf):
        self.samples = samples
        self.tf = tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label, pmask = self.samples[idx]
        x = self.tf(img.convert("RGB"))
        return x, torch.tensor(label, dtype=torch.long), torch.tensor(pmask, dtype=torch.float32)


class DinoLizerLoRA(nn.Module):
    def __init__(self, backbone_id=BACKBONE_ID, num_classes=3):
        super().__init__()
        base = AutoModel.from_pretrained(backbone_id)
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            # Current HF DINOv2 modules use q_proj/v_proj names.
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.1,
            bias="none",
        )
        self.backbone = get_peft_model(base, lora_cfg)
        hidden = base.config.hidden_size  # 768

        self.cls_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_classes),
        )
        # DinoLizer-style 1-layer linear probe over 16x16 patch tokens
        self.patch_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1),
        )

    def forward(self, pixel_values):
        out = self.backbone(pixel_values=pixel_values)
        seq = out.last_hidden_state  # [B, 1 (CLS) + 4 (REG) + 256 (PATCH), 768]
        cls_tok = seq[:, 0, :]
        patch_toks = seq[:, 1 + NUM_REGISTERS:, :]  # [B, 256, 768]

        cls_logits = self.cls_head(cls_tok)
        patch_logits = self.patch_head(patch_toks).squeeze(-1).view(-1, PATCH_GRID, PATCH_GRID)
        return cls_logits, patch_logits


def main():
    print(f"Device: {DEVICE} | bf16: {USE_BF16}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet / DINOv2 stats
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    all_samples = load_three_class_samples()
    print(f"Loaded {len(all_samples)} images (500 per class)")
    split = int(0.8 * len(all_samples))
    train_ds = ThreeClassPatchDataset(all_samples[:split], train_tf)
    val_ds = ThreeClassPatchDataset(all_samples[split:], val_tf)

    # num_workers=0 avoids Windows spawn overhead/errors
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    model = DinoLizerLoRA().to(DEVICE)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable (LoRA + Heads): {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    ce_fn = nn.CrossEntropyLoss()
    bce_fn = nn.BCEWithLogitsLoss()

    best_metrics = {}
    best_accuracy = -1.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y, pm in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            x, y, pm = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True), pm.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                cls_logits, patch_logits = model(x)
                loss = ce_fn(cls_logits, y) + LAMBDA_PATCH * bce_fn(patch_logits, pm)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        scheduler.step()

        model.eval()
        y_true, y_pred, y_prob, ious = [], [], [], []
        with torch.no_grad():
            for x, y, pm in val_loader:
                x = x.to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                    cls_logits, patch_logits = model(x)
                probs = F.softmax(cls_logits.float(), dim=-1).cpu().numpy()
                y_true.extend(y.numpy())
                y_pred.extend(probs.argmax(axis=-1))
                y_prob.extend(probs)

                pm_pred = (torch.sigmoid(patch_logits.float()).cpu().numpy() > 0.5).astype(np.float32)
                pm_true = pm.numpy()
                for i in range(len(y)):
                    if y[i].item() == 1:
                        inter = (pm_pred[i] * pm_true[i]).sum()
                        union = ((pm_pred[i] + pm_true[i]) > 0).sum() + 1e-6
                        ious.append(inter / union)

        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, average="macro"))
        auc = float(roc_auc_score(y_true, np.array(y_prob), multi_class="ovr"))
        miou = float(np.mean(ious)) if ious else 0.0
        train_loss = total_loss / len(train_ds)
        print(f"[Epoch {epoch}] Loss={train_loss:.4f} | Acc={acc*100:.2f}% | Macro F1={f1:.4f} | AUROC={auc:.4f} | Patch IoU={miou:.4f}")
        epoch_metrics = {"epoch": epoch, "train_loss": train_loss, "accuracy": acc, "macro_f1": f1, "auroc": auc, "masked_patch_iou": miou}
        history.append(epoch_metrics)
        with open("training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        # Keep the validation-best weights and scores rather than always overwriting with the last epoch.
        if acc > best_accuracy:
            best_accuracy = acc
            best_metrics = epoch_metrics
            torch.save(model.state_dict(), "dinolizer_lora_rtx4050.pt")
            with open("metrics_summary.json", "w", encoding="utf-8") as f:
                json.dump(best_metrics, f, indent=2)

    # Reload the best validation checkpoint for consistent plots and final outputs.
    model.load_state_dict(torch.load("dinolizer_lora_rtx4050.pt", map_location=DEVICE, weights_only=True))
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y, _ in val_loader:
            x = x.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                cls_logits, _ = model(x)
            y_true.extend(y.numpy())
            y_pred.extend(cls_logits.float().argmax(dim=-1).cpu().numpy())

    # Export Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=200)
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("DINOv2 + LoRA (RTX 4050) Confusion Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=200)
    plt.close()

    # Export 16x16 Patch Heatmap Demo
    masked_idx = [i for i, (_, lbl, _) in enumerate(val_ds.samples) if lbl == 1][:4]
    fig, axes = plt.subplots(len(masked_idx), 3, figsize=(10, 3.2 * len(masked_idx)), dpi=180)
    if len(masked_idx) == 1:
        axes = [axes]
    with torch.no_grad():
        for r_i, s_i in enumerate(masked_idx):
            pil_img, _, gt_mask = val_ds.samples[s_i]
            x = val_tf(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                cls_logits, patch_logits = model(x)
            pred_cls = cls_logits.argmax(dim=-1).item()
            prob_map = torch.sigmoid(patch_logits.float()).squeeze().cpu().numpy()

            heat = np.array(Image.fromarray((prob_map * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)) / 255.0
            gt_up = np.array(Image.fromarray((gt_mask * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)) / 255.0
            img_np = np.array(pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)))

            axes[r_i][0].imshow(img_np); axes[r_i][0].set_title(f"Input (Pred: {CLASS_NAMES[pred_cls]})"); axes[r_i][0].axis("off")
            axes[r_i][1].imshow(img_np); axes[r_i][1].imshow(gt_up, cmap="Reds", alpha=0.45); axes[r_i][1].set_title("GT Mask"); axes[r_i][1].axis("off")
            axes[r_i][2].imshow(img_np); axes[r_i][2].imshow(heat, cmap="jet", alpha=0.5); axes[r_i][2].set_title("DINOv2+LoRA 16x16 Heatmap"); axes[r_i][2].axis("off")

    plt.tight_layout()
    plt.savefig("patch_heatmap_demo.png", dpi=200)
    plt.close()
    print("Done! Saved: dinolizer_lora_rtx4050.pt, metrics_summary.json, confusion_matrix.png, patch_heatmap_demo.png")


if __name__ == "__main__":
    main()
