# DINOv2 + LoRA эрдэм шинжилгээний туршилтын эцсийн тайлан

**Огноо:** 2026-12-19  
**Төсөл:** `C:\Users\mtemu\MUST\must-ctf-detector`  
**Зорилго:** Өгөгдлийн эх сурвалжийн давхцалгүй (disjoint) хуваалт дээр **Frozen DINOv2**, **Frozen ViT-B/16**, **DINOv2 + LoRA (3 seed)** загваруудыг харьцуулж, ангилал болон patch-түвшний локалчлалын чадварыг бие даасан test багц дээр үнэлэх.

---

## 1. Өмнөх прототипийн асуудал ба хийсэн сайжруулалт

Өмнөх `train_dinolizer.py` туршилтад (`Real` болон `Full AI` нь `OpenFakeTiny`-ээс, `Inpainted` нь `CocoGlide`-аас авсан, 15 epoch, validation best epoch 13):
- Validation accuracy `90.67%`, patch IoU `0.3808` гарсан.
- Гэвч тусдаа test багц байхгүй, өөр dataset-үүдийг хольсон тул **source shortcut** үүссэн байж болзошгүйг `test/cat_real.jpg` ба `test/cat_fake.jpg` хоёрт хоёуланд нь `Masked/Inpainted` (`~99.9%`) гэж таамагласан нь харуулсан.

Үүнийг засаж, `research_run/` хавтсанд хуучин үр дүнг дарахгүйгээр дараах судалгааны стандартыг хэрэгжүүллээ:
1. **Нэг эх сурвалжтай, давхцалгүй хуваалт** (`research_prepare.py`)
2. **Тусдаа test багц дээр нэг удаагийн эцсийн үнэлгээ** (`research_train.py`)
3. **Baseline харьцуулалт:** Frozen DINOv2 ба Frozen ViT-B/16
4. **Бодит GT масктай patch локалчлалын үнэлгээ:** IoU болон Dice (зөвхөн `y == 1` буюу masked ангид BCE loss бодож сургасан)
5. **Давтагдах чадвар:** Seed, manifest, epoch бүрийн лог, 3 seed-ийн дундаж ± стандарт хазайлт (`aggregate_summary.json`, `final_results.csv`, `final_results.json`)

---

## 2. Өгөгдлийн сан ба хуваалт

- **Эх үүсвэр:** `ComplexDataLab/OpenFakeTiny` (`config="core"`, `split="train"`), `seed=42`
- **Нийт хэмжээ:** 1,500 зураг (анги тус бүрт 500)
  - `0` — `Real` (OpenFakeTiny real)
  - `1` — `Masked/Inpainted composite` (нэг split доторх real ба fake эх зургаас санамсаргүй `4–9` patch тэгш өнцөгтийг `GaussianBlur(3)`-ээр зөөллөн нааж, бодит `16×16` GT mask үүсгэсэн)
  - `2` — `Full AI` (OpenFakeTiny fake)
- **Хуваалт (`split_manifest.json`, `dataset_summary.json`):**

| Хуваалт | Real | Masked Composite | Full AI | Нийт |
|---|---:|---:|---:|---:|
| Train | 350 | 350 | 350 | 1,050 |
| Validation | 75 | 75 | 75 | 225 |
| Test | 75 | 75 | 75 | 225 |

- **Давхардлын шалгалт (`source_id` SHA-256):** `train ∩ validation = 0`, `train ∩ test = 0`, `validation ∩ test = 0`.

---

## 3. Туршилтын тохиргоо ба параметрийн тоо

- **Тоног төхөөрөмж:** `NVIDIA GeForce RTX 4050 Laptop GPU` (6 GB VRAM), CUDA, `bf16` autocast
- **Гиперпараметр:** `IMG=224`, `GRID=16`, `BATCH=8`, `EPOCHS=10`, `AdamW(lr=2e-4, weight_decay=0.01)`, `num_workers=0`, `pin_memory=True`
- **LoRA тохиргоо:** `r=16`, `lora_alpha=32`, `target_modules=["q_proj", "v_proj"]`, `lora_dropout=0.1`
- **Checkpoint сонголт:** Validation accuracy-аар хамгийн өндөр epoch-ийг сонгож test багц дээр үнэлсэн.

| Загвар | Backbone | Нийт параметр | Сургах параметр | Хувь |
|---|---|---:|---:|---:|
| Frozen ViT-B/16 | `google/vit-base-patch16-224-in21k` | 86,393,091 | 3,843 | 0.0044% |
| Frozen DINOv2 | `facebook/dinov2-with-registers-base` | 86,589,700 | 6,148 | 0.0071% |
| **DINOv2 + LoRA** | `facebook/dinov2-with-registers-base` | **87,179,524** | **595,972** | **0.6836%** |

---

## 4. Бие даасан Test багцын үр дүн (`n = 225`, анги тус бүрт `75`)

`final_results.csv` болон `final_results.json`-ийн баталгаажсан тоон үзүүлэлтүүд:

| Туршилт | Best Val Ep | Best Val Acc | Test Acc | Macro F1 | AUROC (OvR) | Patch IoU | Patch Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vit_seed42` (cls-only) | 5 | 67.11% | **61.78%** | 0.6137 | 0.8081 | — | — |
| `frozen_dinov2_seed42` | 10 | 68.44% | **64.89%** | 0.6455 | 0.8493 | 0.3527 | 0.4661 |
| `dinov2_lora_seed42` | 4 | 86.22% | **88.89%** | 0.8885 | 0.9671 | 0.8467 | 0.9125 |
| `dinov2_lora_seed7` | 6 | 85.33% | **86.22%** | 0.8626 | 0.9579 | 0.8988 | 0.9432 |
| `dinov2_lora_seed123` | 5 | 84.44% | **87.11%** | 0.8718 | 0.9656 | 0.8940 | 0.9386 |
| **DINOv2 + LoRA (3 seed дундаж ± SD)** | — | — | **87.41% ± 1.36%** | **0.8743 ± 0.0131** | **0.9635 ± 0.0049** | **0.8798 ± 0.0288** | **0.9314 ± 0.0166** |

> *Тэмдэглэл:* Стандарт хазайлтыг `ddof=1` (sample SD, `n=3`) томьёогоор бодсон. `research_evaluate.py`-ээр дахин үнэлэхэд (`batch_size=16`) бүх LoRA болон ViT run-д яг **0.0000** зөрүү гарсан; `frozen_dinov2_seed42`-д `bf16` batching-ийн нарийвчлалын улмаас 1/225 жишээнд зөрүү (`64.89%` vs `64.44%`, `Δ = 0.0044`) гарсныг `aggregate_summary.json`-д тэмдэглэв.

### Анги тус бүрийн F1-score (Test багц)

| Загвар | Real F1 | Masked Composite F1 | Full AI F1 |
|---|---:|---:|---:|
| `vit_seed42` | 0.5070 | 0.7342 | 0.6000 |
| `frozen_dinov2_seed42` | 0.5594 | 0.7595 | 0.6174 |
| `dinov2_lora_seed42` | **0.8299** | **0.9934** | **0.8421** |
| `dinov2_lora_seed7` | 0.8026 | 0.9933 | 0.7919 |
| `dinov2_lora_seed123` | 0.8176 | 0.9865 | 0.8112 |

**Гол ажиглалт:**
- Нийт параметрийн ердөө **0.68%** (`596K`)-ийг сургаснаар DINOv2 + LoRA нь Frozen DINOv2-оос **+22.52 нэгж хувиар** (87.41% vs 64.89%), Frozen ViT-B/16-аас **+25.63 нэгж хувиар** (87.41% vs 61.78%) илүү accuracy, patch IoU дээр **0.3527 → 0.8798 (+0.5271)** өсөлт үзүүллээ.
- Гэхдээ алдааны дийлэнх нь **Real vs Full AI** хооронд төвлөрч байна (`dinov2_lora_seed42` confusion matrix: 13 Real → Full AI, 11 Full AI → Real; харин Masked Composite 75/75 зөв). Энэ нь `Masked Composite` анги нь өөр зурагнаас наасан тэгш өнцөгт тул харьцангуй хялбар байгаатай холбоотой.

---

## 5. Зурган баримт ба локалчлалын жишээ

Бүх зургууд `research_run/` хавтсанд хадгалагдсан:
- [model_comparison.png](model_comparison.png) — 3 загварын харьцуулалт (LoRA 3 seed mean ± SD error bar-тай)
- [confusion_matrices.png](confusion_matrices.png) — Frozen DINOv2, Frozen ViT-B/16, DINOv2 + LoRA (seed 42) confusion matrix
- [training_curves.png](training_curves.png) — 10 epoch-ийн train loss, validation accuracy, AUROC, IoU муруйнууд
- [test_heatmap_vs_gt.png](test_heatmap_vs_gt.png) — Сонголтгүй эхний 4 masked + 1 real + 1 fake test зургийн GT mask vs heatmap

**Тогтмол test жишээнүүдийн IoU (`test_heatmap_vs_gt.png`):**
- `test_masked_0425.jpg`: Frozen `0.651` → LoRA `0.907` (Dice `0.951`)
- `test_masked_0426.jpg`: Frozen `0.108` → LoRA `0.886` (Dice `0.939`)
- `test_masked_0427.jpg`: Frozen `0.342` → LoRA `0.972` (Dice `0.986`)
- `test_masked_0428.jpg`: Frozen `0.264` → LoRA `0.897` (Dice `0.946`)
- `test_real_0425.jpg`: Frozen `mean(p)=0.070` (буруу: Full AI), LoRA `mean(p)=0.009` (зөв: Real)
- `test_fake_0425.jpg`: Frozen `mean(p)=0.122` (зөв: Full AI), LoRA `mean(p)=0.071` (зөв: Full AI)

---

## 6. Гадны OOD шалгалт (`test/cat_real.jpg`, `test/cat_fake.jpg`)

> *Тайлбар:* `cat_real.jpg` (`640×824`, 20 KB) ба `cat_fake.jpg` (`1105×1423`, 2.0 MB) нь ижил зохиомжтой, `224×224` хэмжээнд дундаж пикселийн зөрүү `9.31` байгаа хоёр зураг.

| Загвар | `cat_real.jpg` (Real / Masked / Full AI) | `cat_fake.jpg` (Real / Masked / Full AI) |
|---|---|---|
| Хуучин прототип (`dinolizer_lora_rtx4050.pt`) | `0.08% / 99.91% / 0.01%` (**Masked**) | `0.06% / 99.93% / 0.01%` (**Masked**) |
| `frozen_dinov2_seed42` | `7.99% / 19.70% / 72.31%` (Full AI) | `9.34% / 19.43% / 71.23%` (Full AI) |
| `vit_seed42` | `46.92% / 24.71% / 28.37%` (Real) | `30.12% / 30.18% / 39.71%` (Full AI) |
| `dinov2_lora_seed42` | `30.31% / 0.99% / 68.70%` (Full AI) | `10.52% / 0.27% / 89.21%` (Full AI) |
| `dinov2_lora_seed7` | `48.37% / 0.94% / 50.69%` (Full AI) | `43.65% / 0.73% / 55.62%` (Full AI) |
| `dinov2_lora_seed123` | `77.27% / 0.59% / 22.14%` (Real) | `98.04% / 0.17% / 1.80%` (Real) |

- **Сайжирсан зүйл:** Бүх 3 LoRA seed дээр `Masked/Inpainted` магадлал `99.9%`-иас **`< 1%`** (`0.17%–0.99%`) болж буурсан нь өмнөх dataset source shortcut арилсныг баталж байна.
- **Хязгаарлалт:** `Real` vs `Full AI` ялгалт гадны зураг дээр seed-ээс хамаарч тогтворгүй хэвээр байна (`seed42`, `seed7` хоёуланг Full AI гэж, `seed123` хоёуланг Real гэж таамагласан). Энэ нь зөвхөн нэг dataset (`OpenFakeTiny`)-ийн 350/анги train зургаар сургасан загварын domain shift хязгаарлалтыг харуулна.

Дэлгэрэнгүй JSON ба heatmap: [ood_cat_test.json](ood_cat_test.json), [ood_cat_real_heatmap.png](ood_cat_real_heatmap.png), [ood_cat_fake_heatmap.png](ood_cat_fake_heatmap.png).

---

## 7. Судалгааны хязгаарлалт ба дараагийн алхам

Энэхүү туршилтыг эрдэм шинжилгээний тайланд **урьдчилсан/хяналттай харьцуулалт** болгон тайлагнахдаа дараах хязгаарлалтуудыг ил тод дурдах шаардлагатай:
1. **Synthetic masked composite:** `Masked/Inpainted composite` анги нь бодит diffusion inpainting (жишээ нь CocoGlide, BrushNet, Stable Diffusion Inpaint) биш, хоёр өөр зургаас Gaussian-blurred тэгш өнцөгт наасан **synthetic splice** юм. Тиймээс өндөр IoU (`0.8798`) ба ~`99%` F1-ийг бодит seamless inpainting-ийн гүйцэтгэлтэй шууд адилтгахгүй.
2. **Нэг эх dataset, жижиг түүвэр:** 1,050 train / 225 test зураг (`OpenFakeTiny`) ашигласан тул JPEG шахалт, өөр generator, бодит камерын зураг дээрх ерөнхийлөх чадвар (OOD) хязгаарлагдмал.
3. **Baseline seed-ийн тоо:** LoRA загварыг 3 seed-ээр давтсан бол `frozen_dinov2` ба `vit` baseline-ийг зөвхөн `seed 42`-оор ажиллуулсан. Мөн `vit_seed42` нь classification-only (patch head-гүй) тул локалчлалын харьцуулалтад ороогүй.
4. **Overfitting шинж:** LoRA run-уудын `train_loss` 7–10-р epoch дээр `0.01–0.03` хүртэл унасан ч validation accuracy 4–6-р epoch орчим оргилдоо хүрсэн тул early stopping / data augmentation (JPEG, color jitter, resize) нэмбэл сайжрах магадлалтай.

**Цаашид хийвэл зохих өргөтгөлүүд:**
- Бодит diffusion inpainting dataset (жишээ нь CocoGlide, AutoSplice, CASIAv2) дээр Real/Fake ижил эх үүсвэртэйгээр нэмж үнэлэх.
- Real vs Full AI-ийн OOD чадварыг сайжруулахын тулд өгөгдлийн хэмжээг нэмж, олон төрлийн AI generator (SDXL, Flux, Midjourney гэх мэт) ба JPEG/resize augmentation оруулах.
- Unfrozen / last-block fine-tuned ViT болон LoRA rank (`r=8, 16, 32`) ablation туршилт хийх.

---

## 8. Давтагдах чадварын файлууд

- Скриптүүд: [../research_prepare.py](../research_prepare.py), [../research_train.py](../research_train.py), [../research_evaluate.py](../research_evaluate.py)
- Өгөгдлийн manifest & шалгалт: [split_manifest.json](split_manifest.json), [dataset_summary.json](dataset_summary.json)
- Үр дүн & лог: [final_results.csv](final_results.csv), [final_results.json](final_results.json), [aggregate_summary.json](aggregate_summary.json), `*_history.json`, `*_test.json`
- Загварын жин (checkpoint): `frozen_dinov2_seed42.pt`, `vit_seed42.pt`, `dinov2_lora_seed42.pt`, `dinov2_lora_seed7.pt`, `dinov2_lora_seed123.pt`
- Зургууд: [model_comparison.png](model_comparison.png), [confusion_matrices.png](confusion_matrices.png), [training_curves.png](training_curves.png), [test_heatmap_vs_gt.png](test_heatmap_vs_gt.png), [ood_cat_real_heatmap.png](ood_cat_real_heatmap.png), [ood_cat_fake_heatmap.png](ood_cat_fake_heatmap.png)
