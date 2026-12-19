"""Aggregate research metrics, generate publication-style figures, and run OOD checks."""
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, roc_auc_score

from research_train import ROOT, IMG, GRID, CLASSES, DEVICE, BF16, TF, ImageSet, Net

SHORT_CLASSES = ["Real", "Masked\nComposite", "Full AI"]
OOD_IMAGES = [Path("test/cat_real.jpg"), Path("test/cat_fake.jpg")]


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable), "trainable_pct": float(100.0 * trainable / total)}


def verify_manifest(manifest):
    rows = manifest["samples"]
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    counts = {s: {str(c): sum(r["label"] == c for r in rs) for c in range(3)} for s, rs in by_split.items()}
    sets = {s: set(r["source_id"] for r in rs) for s, rs in by_split.items()}
    overlaps = {
        "train_validation": len(sets["train"] & sets["validation"]),
        "train_test": len(sets["train"] & sets["test"]),
        "validation_test": len(sets["validation"] & sets["test"]),
    }
    return {
        "dataset": manifest.get("dataset"),
        "config": manifest.get("config"),
        "source_split": manifest.get("source_split"),
        "seed": manifest.get("seed"),
        "total_samples": len(rows),
        "split_class_counts": counts,
        "source_id_overlaps": overlaps,
    }


def predict_split(kind, seed, rows):
    model = Net(kind).to(DEVICE)
    params = count_params(model)
    ckpt = ROOT / f"{kind}_seed{seed}.pt"
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.eval()
    loader = DataLoader(ImageSet(rows), batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    ys, probs, preds, patch_probs, gt_masks = [], [], [], [], []
    with torch.inference_mode():
        for x, y, m in loader:
            x = x.to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=BF16):
                logits, pl = model(x)
            pr = F.softmax(logits.float(), -1).cpu().numpy()
            ys.extend(y.numpy().tolist())
            probs.extend(pr.tolist())
            preds.extend(pr.argmax(1).tolist())
            if pl is not None:
                patch_probs.extend(torch.sigmoid(pl.float()).cpu().numpy())
            else:
                patch_probs.extend([None] * len(y))
            gt_masks.extend(m.numpy())
    ious, dices = [], []
    for y_val, pp, gm in zip(ys, patch_probs, gt_masks):
        if y_val == 1 and pp is not None:
            pm = pp > 0.5
            gt = gm > 0.5
            inter = np.logical_and(pm, gt).sum()
            union = np.logical_or(pm, gt).sum()
            ious.append(float(inter / (union + 1e-8)))
            dices.append(float(2 * inter / (pm.sum() + gt.sum() + 1e-8)))
    cm = confusion_matrix(ys, preds, labels=[0, 1, 2])
    metrics = {
        "accuracy": float(accuracy_score(ys, preds)),
        "macro_f1": float(f1_score(ys, preds, average="macro")),
        "auroc_ovr": float(roc_auc_score(ys, np.array(probs), multi_class="ovr")),
        "masked_patch_iou": float(np.mean(ious)) if ious else None,
        "masked_patch_dice": float(np.mean(dices)) if dices else None,
        "confusion_matrix": cm.tolist(),
        "params": params,
    }
    return model, metrics, ys, preds, probs, patch_probs, gt_masks


def overlay_heatmap(img_rgb, prob_grid, alpha=0.50):
    img_arr = np.asarray(img_rgb.resize((IMG, IMG)), dtype=np.float32) / 255.0
    up = np.asarray(
        Image.fromarray((np.clip(prob_grid, 0, 1) * 255).astype(np.uint8)).resize((IMG, IMG), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    heat = plt.get_cmap("jet")(up)[..., :3]
    return np.clip((1 - alpha) * img_arr + alpha * heat, 0, 1)


def run_ood(model, img_path):
    im = Image.open(img_path).convert("RGB")
    x = TF(im).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=BF16):
            logits, pl = model(x)
        pr = F.softmax(logits.float(), -1).cpu().numpy()[0]
        pp = torch.sigmoid(pl.float()).cpu().numpy()[0] if pl is not None else None
    pred_idx = int(pr.argmax())
    return {
        "image": str(img_path),
        "predicted_class": CLASSES[pred_idx],
        "predicted_index": pred_idx,
        "probabilities": {CLASSES[i]: float(pr[i]) for i in range(3)},
    }, im, pp


def plot_confusion_matrices(cm_dict, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=200)
    titles = [
        ("frozen_dinov2_seed42", "Frozen DINOv2 (seed 42)"),
        ("vit_seed42", "Frozen ViT-B/16 (seed 42)"),
        ("dinov2_lora_seed42", "DINOv2 + LoRA (seed 42)"),
    ]
    for ax, (key, title) in zip(axes, titles):
        cm = np.array(cm_dict[key]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=75)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(SHORT_CLASSES, fontsize=8.5)
        ax.set_yticklabels(SHORT_CLASSES, fontsize=8.5)
        ax.set_xlabel("Predicted", fontsize=9.5)
        if ax is axes[0]:
            ax.set_ylabel("True", fontsize=9.5)
        acc = cm_dict[key]["accuracy"] * 100
        ax.set_title(f"{title}\nTest Acc: {acc:.2f}%", fontsize=10, fontweight="bold")
        for i in range(3):
            for j in range(3):
                val = cm[i, j]
                pct = 100.0 * val / cm[i].sum()
                color = "white" if val > 40 else "black"
                ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=8.5)
    fig.suptitle("Disjoint Test Set Confusion Matrices (n = 225, 75 per class)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_model_comparison(eval_metrics, agg_lora, out_path):
    labels = ["Test\nAccuracy", "Macro\nF1", "AUROC\n(OvR)", "Masked\nPatch IoU", "Masked\nPatch Dice"]
    vit_vals = [
        eval_metrics["vit_seed42"]["accuracy"],
        eval_metrics["vit_seed42"]["macro_f1"],
        eval_metrics["vit_seed42"]["auroc_ovr"],
        0.0,
        0.0,
    ]
    frozen_vals = [
        eval_metrics["frozen_dinov2_seed42"]["accuracy"],
        eval_metrics["frozen_dinov2_seed42"]["macro_f1"],
        eval_metrics["frozen_dinov2_seed42"]["auroc_ovr"],
        eval_metrics["frozen_dinov2_seed42"]["masked_patch_iou"],
        eval_metrics["frozen_dinov2_seed42"]["masked_patch_dice"],
    ]
    lora_means = [
        agg_lora["accuracy"]["mean"],
        agg_lora["macro_f1"]["mean"],
        agg_lora["auroc_ovr"]["mean"],
        agg_lora["masked_patch_iou"]["mean"],
        agg_lora["masked_patch_dice"]["mean"],
    ]
    lora_stds = [
        agg_lora["accuracy"]["std"],
        agg_lora["macro_f1"]["std"],
        agg_lora["auroc_ovr"]["std"],
        agg_lora["masked_patch_iou"]["std"],
        agg_lora["masked_patch_dice"]["std"],
    ]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=200)
    b1 = ax.bar(x - w, vit_vals, w, label="Frozen ViT-B/16 (cls-only, seed 42)", color="#7A869A")
    b2 = ax.bar(x, frozen_vals, w, label="Frozen DINOv2 (seed 42)", color="#4C9AFF")
    b3 = ax.bar(x + w, lora_means, w, yerr=lora_stds, capsize=4, label="DINOv2 + LoRA (mean ± std, 3 seeds)", color="#00875A")

    for i, bar in enumerate(b1):
        h = bar.get_height()
        txt = "N/A" if i >= 3 else f"{h:.3f}"
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, txt, ha="center", va="bottom", fontsize=7.5)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    for bar, err in zip(b3, lora_stds):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + err + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("Disjoint Test Set Comparison: Baselines vs DINOv2 + LoRA (n = 225)", fontsize=12, fontweight="bold", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, fontsize=8.5, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_training_curves(out_path):
    runs = [
        ("frozen_dinov2_seed42", "Frozen DINOv2 (s42)", "#4C9AFF", "--"),
        ("vit_seed42", "Frozen ViT-B/16 (s42)", "#7A869A", ":"),
        ("dinov2_lora_seed42", "DINOv2+LoRA (s42)", "#00875A", "-"),
        ("dinov2_lora_seed7", "DINOv2+LoRA (s7)", "#36B37E", "-"),
        ("dinov2_lora_seed123", "DINOv2+LoRA (s123)", "#006644", "-"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=200)
    specs = [
        (axes[0, 0], "train_loss", "Training Loss", "Loss"),
        (axes[0, 1], "accuracy", "Validation Accuracy", "Accuracy"),
        (axes[1, 0], "auroc_ovr", "Validation AUROC (OvR)", "AUROC"),
        (axes[1, 1], "masked_patch_iou", "Validation Masked Patch IoU", "IoU"),
    ]
    for key, label, color, ls in runs:
        hist = json.loads((ROOT / f"{key}_history.json").read_text(encoding="utf-8"))
        eps = [h["epoch"] for h in hist]
        for ax, metric, _, _ in specs:
            vals = [h[metric] for h in hist]
            if any(v is None for v in vals):
                continue
            ax.plot(eps, vals, label=label, color=color, linestyle=ls, marker="o", markersize=3.5, linewidth=1.8)
    for ax, _, title, ylabel in specs:
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xticks(range(1, 11))
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0, 1].legend(loc="center right", bbox_to_anchor=(0.99, 0.42), fontsize=7.8, frameon=True)
    fig.suptitle("Training & Validation Curves Across All Research Runs (10 Epochs)", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_heatmap_vs_gt(test_rows, frozen_out, lora_out, out_path):
    masked_idxs = [i for i, r in enumerate(test_rows) if r["label"] == 1][:4]
    real_idx = next(i for i, r in enumerate(test_rows) if r["label"] == 0)
    fake_idx = next(i for i, r in enumerate(test_rows) if r["label"] == 2)
    selected = masked_idxs + [real_idx, fake_idx]

    _, _, _, f_preds, _, f_pp, gt_masks = frozen_out
    _, _, _, l_preds, _, l_pp, _ = lora_out

    fig, axes = plt.subplots(len(selected), 4, figsize=(11.5, 2.75 * len(selected)), dpi=180)
    col_titles = ["Input Image", "GT Patch Mask (16×16)", "Frozen DINOv2 Heatmap", "DINOv2+LoRA (s42) Heatmap"]
    for c, ct in enumerate(col_titles):
        axes[0, c].set_title(ct, fontsize=10, fontweight="bold", pad=8)

    for row_i, idx in enumerate(selected):
        r = test_rows[idx]
        im = Image.open(r["path"]).convert("RGB")
        gt = gt_masks[idx]
        true_lbl = CLASSES[r["label"]]

        axes[row_i, 0].imshow(im.resize((IMG, IMG)))
        axes[row_i, 0].set_ylabel(f"{Path(r['path']).name}\nTrue: {true_lbl}", fontsize=7.5)

        axes[row_i, 1].imshow(gt, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[row_i, 1].set_xlabel("All 0 (no mask)" if r["label"] != 1 else f"Masked patches: {int((gt > 0.5).sum())}/256", fontsize=7.5)

        f_ov = overlay_heatmap(im, f_pp[idx])
        axes[row_i, 2].imshow(f_ov)
        if r["label"] == 1:
            pm = f_pp[idx] > 0.5
            gm = gt > 0.5
            inter = np.logical_and(pm, gm).sum()
            union = np.logical_or(pm, gm).sum()
            iou = inter / (union + 1e-8)
            axes[row_i, 2].set_xlabel(f"Pred: {CLASSES[f_preds[idx]]}\nIoU={iou:.3f}", fontsize=7.5)
        else:
            axes[row_i, 2].set_xlabel(f"Pred: {CLASSES[f_preds[idx]]}\nmean(p)={f_pp[idx].mean():.3f}", fontsize=7.5)

        l_ov = overlay_heatmap(im, l_pp[idx])
        axes[row_i, 3].imshow(l_ov)
        if r["label"] == 1:
            pm = l_pp[idx] > 0.5
            gm = gt > 0.5
            inter = np.logical_and(pm, gm).sum()
            union = np.logical_or(pm, gm).sum()
            iou = inter / (union + 1e-8)
            dice = 2 * inter / (pm.sum() + gm.sum() + 1e-8)
            axes[row_i, 3].set_xlabel(f"Pred: {CLASSES[l_preds[idx]]}\nIoU={iou:.3f} | Dice={dice:.3f}", fontsize=7.5)
        else:
            axes[row_i, 3].set_xlabel(f"Pred: {CLASSES[l_preds[idx]]}\nmean(p)={l_pp[idx].mean():.3f}", fontsize=7.5)

        for c in range(4):
            axes[row_i, c].set_xticks([])
            axes[row_i, c].set_yticks([])

    fig.suptitle("Fixed Test Samples: Ground-Truth Mask vs Predicted Patch Heatmaps", fontsize=12, fontweight="bold", y=1.005)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def save_ood_heatmap(img_rgb, prob_grid, title, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=180)
    axes[0].imshow(img_rgb.resize((IMG, IMG)))
    axes[0].set_title("Input", fontsize=10)
    axes[0].axis("off")
    axes[1].imshow(overlay_heatmap(img_rgb, prob_grid))
    axes[1].set_title(title, fontsize=9)
    axes[1].axis("off")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def main():
    manifest = json.loads((ROOT / "split_manifest.json").read_text(encoding="utf-8"))
    manifest_check = verify_manifest(manifest)
    test_rows = [r for r in manifest["samples"] if r["split"] == "test"]
    print("MANIFEST CHECK:", json.dumps(manifest_check, indent=2))

    saved_results = json.loads((ROOT / "final_results.json").read_text(encoding="utf-8"))
    eval_metrics = {}
    ood_results = {}
    frozen_out = None
    lora42_out = None

    for kind, seed in [
        ("frozen_dinov2", 42),
        ("vit", 42),
        ("dinov2_lora", 42),
        ("dinov2_lora", 7),
        ("dinov2_lora", 123),
    ]:
        key = f"{kind}_seed{seed}"
        print(f"Evaluating {key} on GPU ({DEVICE}, bf16={BF16})...", flush=True)
        model, metrics, ys, preds, probs, pp, gm = predict_split(kind, seed, test_rows)
        metrics["best_validation_epoch"] = saved_results[key]["best_validation_epoch"]
        metrics["best_validation_accuracy"] = saved_results[key]["best_validation_accuracy"]
        metrics["classification_report"] = saved_results[key]["classification_report"]
        eval_metrics[key] = metrics

        if key == "frozen_dinov2_seed42":
            frozen_out = (model, metrics, ys, preds, probs, pp, gm)
        if key == "dinov2_lora_seed42":
            lora42_out = (model, metrics, ys, preds, probs, pp, gm)

        ood_results[key] = []
        for img_p in OOD_IMAGES:
            if img_p.exists():
                rec, im, heat = run_ood(model, img_p)
                ood_results[key].append(rec)
                if key == "dinov2_lora_seed42" and heat is not None:
                    out_p = ROOT / f"ood_{img_p.stem}_heatmap.png"
                    pred_lbl = rec["predicted_class"]
                    conf = rec["probabilities"][pred_lbl] * 100
                    save_ood_heatmap(im, heat, f"LoRA s42: {pred_lbl} ({conf:.1f}%)", out_p)

        if key not in ("frozen_dinov2_seed42", "dinov2_lora_seed42"):
            del model
            torch.cuda.empty_cache()

    lora_keys = ["dinov2_lora_seed42", "dinov2_lora_seed7", "dinov2_lora_seed123"]
    agg_lora = {}
    for mkey in ("accuracy", "macro_f1", "auroc_ovr", "masked_patch_iou", "masked_patch_dice"):
        vals = [saved_results[k][mkey] for k in lora_keys]
        agg_lora[mkey] = {
            "values": vals,
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    # Check delta vs saved final_results.json (should match closely)
    verification_deltas = {
        k: abs(eval_metrics[k]["accuracy"] - saved_results[k]["accuracy"]) for k in eval_metrics
    }

    summary = {
        "device": torch.cuda.get_device_name(0),
        "bf16": BF16,
        "manifest_verification": manifest_check,
        "dinov2_lora_3seed_aggregate": agg_lora,
        "experiments": eval_metrics,
        "verification_accuracy_deltas": verification_deltas,
        "ood_sample_images": ood_results,
    }
    (ROOT / "aggregate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ROOT / "ood_cat_test.json").write_text(json.dumps(ood_results, indent=2), encoding="utf-8")

    plot_confusion_matrices(eval_metrics, ROOT / "confusion_matrices.png")
    plot_model_comparison(eval_metrics, agg_lora, ROOT / "model_comparison.png")
    plot_training_curves(ROOT / "training_curves.png")
    plot_heatmap_vs_gt(test_rows, frozen_out, lora42_out, ROOT / "test_heatmap_vs_gt.png")

    print("\nAGGREGATE LORA (3 seeds, sample std ddof=1):")
    for mkey, d in agg_lora.items():
        print(f"  {mkey}: mean={d['mean']:.4f} +/- {d['std']:.4f} (min={d['min']:.4f}, max={d['max']:.4f})")
    print("\nVERIFICATION DELTAS (re-eval vs saved):", verification_deltas)
    print("\nOOD CAT SAMPLES:")
    print(json.dumps(ood_results, indent=2))
    print("\nSAVED ALL ARTIFACTS SUCCESSFULLY.")


if __name__ == "__main__":
    main()
