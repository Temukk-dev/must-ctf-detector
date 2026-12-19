# DINOv2 + LoRA 3 ангиллын сургалтын явцын тайлан

Огноо: 2026-12-18  
Ажилласан орчин: Windows 11, Python 3.11.15, `.venv`, PyTorch 2.6.0+cu124, NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)

## Товч дүгнэлт

5 epoch бүхий сургалт GPU дээр бүрэн дууссан. Эцсийн accuracy 85.67%, macro F1 0.8617, AUROC 0.9587 гарсан. Ангилалтын үзүүлэлт боломжийн боловч inpaint хэсгийг patch түвшинд заах IoU 0.3291 тул localization/heatmap-ийг одоогоор найдвартай гэж үзэхэд сул байна. Эдгээр тоо нь зөвхөн энэ туршилтын train/validation хуваалтад хамаарна.

## Загвар ба тохиргоо

- Backbone: `facebook/dinov2-with-registers-base` (DINOv2 ViT-base, 4 register token).
- Fine-tuning: LoRA rank 16, alpha 32, dropout 0.1; DINOv2-ийн `q_proj`, `v_proj` дээр adapter холбосон.
- Ангиллын толгой: CLS token-оос 3 ангилал.
- Patch толгой: 256 patch token тус бүрт сэжигтэй эсэх logit гаргана.
- Зургийн хэмжээ: 224×224; patch зураглал: 16×16.
- Batch size 16, 5 epoch, learning rate 3e-4, DataLoader `num_workers=0`.
- GPU-н PyTorch баталгаа: CUDA боломжтой, bf16 дэмжсэн, төхөөрөмж `NVIDIA GeForce RTX 4050 Laptop GPU`. Ажлын явцад хэмжсэн GPU memory 2,816 MiB / 6,141 MiB байсан.
- Нийт параметр 87,179,524; сургасан LoRA ба толгойн параметр 595,972 (0.68%).

Энд “ViT болон DINOv2 + LoRA гурвыг ашигласан” гэдэг нь гурван тусдаа загвар ажиллуулсан гэсэн үг биш. Энэ туршилтад DINOv2 нь ViT төрлийн backbone; түүн дээр LoRA fine-tuning ба хоёр толгой нэмсэн. Тусдаа стандарт ViT baseline сургаж харьцуулаагүй.

## Dataset

1. [ComplexDataLab/OpenFakeTiny](https://huggingface.co/datasets/ComplexDataLab/OpenFakeTiny), `core` тохиргоо, `train` split: `image`, `prompt`, `label`, `model`, `type`, `release_date` баганатай. `label` нь текст `real`/`fake`. `real` 500, `fake` 500 сонгосон.
2. [nebula/CocoGlide](https://huggingface.co/datasets/nebula/CocoGlide), `glide` split: `key`, `image`, `mask`, `label`, `prompt` баганатай. `label` нь `int32`; шалгасан жишээнүүд `1` байв. Маскыг grayscale болгон 16×16 болгон багасгаад тэгээс их пикселийг inpaint гэж тэмдэглэсэн; хүчинтэй mask-тай 500 жишээ сонгосон.

Нийт 1,500 зураг, анги тус бүр 500. Жишээнүүдийг санамсаргүй хутгаад 80/20 train/validation болгон хуваасан. Validation 300 орчим зурагтай; тусдаа test split дээр үнэлгээ хийгээгүй. Hugging Face рүү нэвтрээгүй тул анхааруулга гарсан. Windows symlink дэмжихгүйгээс cache илүү диск ашиглаж болзошгүй гэсэн сануулга байсан.

## Epoch-ийн явц

| Epoch | Train loss | Accuracy | Macro F1 | AUROC | Masked patch IoU |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.5290 | 69.33% | 0.6948 | 0.8728 | 0.0637 |
| 2 | 0.9692 | 74.00% | 0.7252 | 0.9144 | 0.3608 |
| 3 | 0.6405 | 84.33% | 0.8452 | 0.9532 | 0.3688 |
| 4 | Логт тусдаа хадгалагдаагүй | Тайлангийн JSON-д байхгүй | — | — | — |
| 5 | 0.3561 | 85.67% | 0.8617 | 0.9587 | 0.3291 |

Epoch 4-ийн мөр алга: сургалтын процессын терминалын poll-оос тухайн үеийн progress харагдсан ч validation хэмжүүр хэвлэгдсэн мөрийг тусад нь хадгалаагүй. Код epoch бүрийн үр дүнг файлд логлохгүй, зөвхөн хамгийн сүүлийн epoch-ийн үзүүлэлтийг `metrics_summary.json`-д бичдэг. Тиймээс энэ тайланд epoch 4-ийн хэмжүүрийг таамаглан нөхөөгүй.

## Heatmap ба GT mask

Heatmap бол patch толгойн 16×16 sigmoid оноог 224×224 болгож сунгаад эх зураг дээр өнгөөр давхарласан дүрслэл. Өнгө нь загвар тухайн хэсгийг patch-ийн хувьд сэжигтэй гэж хэр өндөр оноолсныг үзүүлнэ; энэ нь ангиллын баталгаа ч биш, өөрөө тайлбарлах боломж ч биш.

GT mask (ground-truth mask) нь CocoGlide dataset-ээс ирсэн жишээний засвар орсон хэсгийг тэмдэглэсэн “зөв хариу” зураглал. Тайлангийн heatmap demo-д зүүн талд оролт ба ангиллын таамаг, дунд нь GT mask, баруунд загварын heatmap байрлана. `masked_patch_iou=0.3291` гэдэг нь validation дахь inpainted зурагт, 0.5 босгоор хоёртын болгосон таамаг mask ба GT mask-ийн огтлолцол/нийлбэрийн дундаж 0.3291 гэсэн үг. Энэ нь patch байршлыг олох чадварыг илэрхийлэх ба ангилалтын accuracy-тай адил хэмжүүр биш.

Зөвхөн CocoGlide sample-д жинхэнэ GT mask байсан. Real болон full-AI зургуудын patch mask-ийг код бүхэлд нь 0 болон 1 гэж оноосон; full-AI бүхэл зурагт patch толгой бүх patch-ийг эерэг болгох зорилго авсан. Ийм шошголол нь “засварын яг хил хязгаар”-ыг заахгүй тул heatmap-ийг тайлбарлахад сул тал болно.

## Засвар, анхааруулга

- Скриптэд `load_three_class_samples()` нэмэн бодит dataset-ийн split/column/label форматтай тааруулсан.
- Эхний эхлүүлэлт PEFT `query`/`value` target олсонгүй гэж зогссон. Бодит DINOv2 модуль `q_proj`/`v_proj` байсныг шалгаж зассаны дараа сургалт хэвийн дууссан.
- CUDA PyTorch cu124 болон шаардлагатай сангуудыг `.venv`-д суулгасан.
- CPU fallback хийгээгүй; CUDA=True, bf16=True.
- Сургалтын эхэнд pipeline дунд RAM working set ойролцоогоор 3.45 GB хэмжигдсэн; энэ нь тухайн агшны process хэмжилт, peak RAM биш. Dataset зургийг RAM-д хадгалж, PIL resize/augmentation CPU талд хийдэг учраас RAM/CPU ачаалал мэдэгдэхүйц байна. GPU utilization-ийн агшин зуурын утга бага гарч болох ба sampling-аар хэмжсэн утгыг нийт сургалтын дундаж гэж ойлгож болохгүй.

## Үүссэн файлууд

- `dinolizer_lora_rtx4050.pt` — 348,859,494 байт.
- `metrics_summary.json` — epoch 5-ын эцсийн хэмжүүр.
- `confusion_matrix.png` — validation confusion matrix.
- `patch_heatmap_demo.png` — input, GT mask, patch heatmap-ийн жишээнүүд.

## Сайжруулах санал

- Epoch бүрийн loss/accuracy/F1/AUROC/IoU-г CSV эсвэл JSONL-д бодитоор бичиж, дараагийн тайланд бүрэн epoch түүх хадгалах.
- Бодит ViT baseline болон DINOv2 frozen/LoRA хувилбаруудыг ижил train/validation/test split, seed, өгөгдлөөр тус тус сургаж харьцуулах.
- Dataset split-ийг эхнээс нь тогтмол хадгалж, тусдаа test set ашиглах; үр дүнг давтагдахуйц болгох.
- Patch localization-ийг сайжруулахын тулд бодит mask ашигласан жишээнүүдэд patch head-ийг сургах, маскны resize/threshold-ийг шалгах, IoU-гаас гадна Dice болон pixel-level precision/recall тайлагнах.
- RAM/CPU bottleneck-ийг бууруулахдаа image preprocessing/caching болон batch pipeline-г хэмжилтээр оновчлох; GPU utilization-ийн хугацааны цуваа болон peak VRAM/RAM хэмжих.
