# Туршилтын үр дүнгийн товч дүгнэлт (Summary)

**Огноо:** 2026-12-19
**Төслийн зам:** `C:\Users\mtemu\MUST\must-ctf-detector`
**Дэлгэрэнгүй тайлан:** `research_run/research_report_mn.md`

---

## 1. Гол үр дүн — disjoint test (`n = 225`, анги тус бүр 75)

| Туршилт | Сургасан параметр | Best Val Ep | Test Acc | Macro F1 | AUROC (OvR) | Patch IoU | Patch Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
| vit_seed42 (frozen ViT-B/16) | 3,843 (0.0044%) | 5 | 61.78% | 0.6137 | 0.8081 | — | — |
| frozen_dinov2_seed42 | 6,148 (0.0071%) | 10 | 64.89% | 0.6455 | 0.8493 | 0.3527 | 0.4661 |
| dinov2_lora_seed42 | 595,972 (0.6836%) | 4 | 88.89% | 0.8885 | 0.9671 | 0.8467 | 0.9125 |
| dinov2_lora_seed7 | 595,972 (0.6836%) | 6 | 86.22% | 0.8626 | 0.9579 | 0.8988 | 0.9432 |
| dinov2_lora_seed123 | 595,972 (0.6836%) | 5 | 87.11% | 0.8718 | 0.9656 | 0.8940 | 0.9386 |
| **DINOv2 + LoRA (3 seed дундаж ± SD)** | **0.6836%** | — | **87.41% ± 1.36%** | **0.8743 ± 0.0131** | **0.9635 ± 0.0049** | **0.8798 ± 0.0288** | **0.9314 ± 0.0166** |

**Гол дүгнэлт:** Нийт параметрийн 0.68%-ийг сургаснаар DINOv2 + LoRA нь Frozen DINOv2-оос **+22.52 pp**, Frozen ViT-B/16-аас **+25.63 pp** илүү test accuracy, patch IoU `0.3527 → 0.8798` (+0.5271) харуулсан.

## 2. Өгөгдөл

- Эх үүсвэр: `ComplexDataLab/OpenFakeTiny` (`core`, train), 1,500 зураг, seed=42
- Анги: `0=Real`, `1=Masked/Inpainted composite` (synthetic splice + Gaussian blur, бодит GT 16×16 mask), `2=Full AI`
- Хуваалт: Train 1,050 / Val 225 / Test 225 — `source_id` давхардал 0
- Tохиргоо: RTX 4050 Laptop (6 GB), bf16, batch=8, 10 epoch, AdamW lr=2e-4, LoRA r=16 α=32 on q_proj/v_proj

## 3. OOD шалгалт (`test/cat_real.jpg`, `test/cat_fake.jpg`)

- Хуучин прототип: хоёр зурагт хоёуланд `Masked/Inpainted ~99.9%` (dataset source shortcut)
- Шинэ LoRA (3 seed): Masked магадлал `< 1%` (0.17%–0.99%) → shortcut арилсан
- Real vs Full AI: seed-ээс хамаарч тогтворгүй (seed42/7 → Full AI, seed123 → Real) — domain shift хязгаарлалт

## 4. Чухал хязгаарлалт

- Masked/Inpainted нь бодит diffusion inpainting биш, synthetic splice → IoU/F1-ийг бодит inpainting-тэй адилтгахгүй
- Нэг dataset (OpenFakeTiny), жижиг түүвэр → OOD ерөнхийлөх чадвар хязгаарлагдмал
- Baseline (ViT, frozen DINOv2) зөвхөн seed=42; vit нь classification-only (patch head-гүй)
- LoRA train_loss 7–10 epoch дээр ~0.01–0.03 хүртэл унасан → augmentation/early stopping хэрэгтэй

## 5. Файлууд (`research_run/`)

- Тайлан: `research_report_mn.md`
- Тоон үр дүн: `final_results.csv`, `final_results.json`, `aggregate_summary.json`, `split_manifest.json`, `dataset_summary.json`, `*_history.json`, `*_test.json`, `ood_cat_test.json`
- Графикууд: `model_comparison.png`, `confusion_matrices.png`, `training_curves.png`, `test_heatmap_vs_gt.png`, `ood_cat_real_heatmap.png`, `ood_cat_fake_heatmap.png`
- Скриптүүд (төсслийн үндсэн хавтас): `research_prepare.py`, `research_train.py`, `research_evaluate.py`
- Checkpoint (`*.pt`, ~1.6 GB) ба dataset (`data/`, ~1.1 GB) zip-д оруулаагүй — `research_prepare.py`-ээр дахин үүсгэж болно.
