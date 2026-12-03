# Datasets & Training Data Recipe

GAR-v2 and GAR-Lite are trained exclusively on **audited, reformatted, or sampled subsets of publicly available datasets** (including GAR-v1, DAM-1.5M, ImageNet-21K, VCR, Osprey-QA, and Honey-Data-15M). We do **not** redistribute third-party images or re-upload upstream corpora.

Instead, we release a lightweight **Data Recipe & Filtered-Index bundle** (`laolida-w/GAR-v2-Data`) containing only the high-compute incremental artifacts that cannot be cheaply reproduced from raw upstream files:

1. **Multi-View Audit Keep-Indices** for DAM-1.5M (`861,955 / 1,456,787` kept) and Fine-Grained Dataset-456K (`279,534 / 424,508` kept), obtained via Qwen3.5-27B automated category & boundary faithfulness auditing.
2. **LLM-Rewritten Osprey GAR Annotations** (`115,323` rows across short-form, part-level, conversation, and LVIS pos/neg), with `<regionX>` references rewritten into native GAR `<PromptX>` format and relative `coco/train2017/...` image paths.
3. **GAR-Lite 90K Sampling Indices** (the exact 60K regional + 30K general stratified prompt selection used for Stage-1 Cold-Start SFT and Stage-2 Dual-Teacher OPD).

---

## 1. GAR-v2 Training Mixture (2.00M Samples)

| Group | Subset | Kept Samples | Source | What We Provide |
| :--- | :--- | ---: | :--- | :--- |
| **Detailed Caption** (1,141,489) | Audited DAM | 861,955 | [Describe-Anything-1.5M (DAM)](https://huggingface.co/datasets/nvidia/describe-anything-dataset) | Keep-indices (`dam_kept_indices.json`) + `apply_audit_indices.py` |
| | Audited Fine-Grained-456K | 279,534 | [GAR-v1](https://arxiv.org/abs/2510.18876) (ImageNet-21K masks) | Keep-indices (`imagenet_kept_indices.json`) + `apply_audit_indices.py` |
| **Region Reasoning** (860,811) | GAR-v1 Relation & Mirror (6 files) | 511,111 | GAR-v1 (PSG + RGBD-Mirror) | Use directly from GAR-v1 release |
| | VCR MCQ ($\le 8$ prompts) | 234,377 | [VCR (train + val)](https://visualcommonsense.com/) | Deterministic `[person0]` $\to$ `<Prompt0>` + COCO RLE conversion |
| | Osprey-QA (4 files) | 115,323 | [Osprey-724K](https://github.com/CircleRadon/Osprey) (COCO `train2017`) | Rewritten `<PromptX>` JSONs (no images) |
| **Total** | **GAR-v2 Mixture** | **2,002,300** | — | — |

### Applying Audited Keep-Indices

After downloading the upstream DAM-1.5M and GAR-v1 Fine-Grained-456K annotation JSONs and our recipe bundle:

```bash
hf download laolida-w/GAR-v2-Data \
  --repo-type dataset --local-dir data/GAR-v2-Recipe

# Filter upstream DAM-1.5M (1,456,787 -> 861,955)
python train/sft/data/apply_audit_indices.py \
  --source /path/to/DAM_1.5M_dataset_new.json \
  --indices data/GAR-v2-Recipe/audit_indices/dam_kept_indices.json \
  --output data/GAR-v2-Data/dam_audited_862k.json \
  --image-root /path/to/describe-anything-dataset

# Filter upstream Fine-Grained-456K (424,508 -> 279,534)
python train/sft/data/apply_audit_indices.py \
  --source /path/to/imagenet-21k_424508.json \
  --indices data/GAR-v2-Recipe/audit_indices/imagenet_kept_indices.json \
  --output data/GAR-v2-Data/fine_grained_audited_280k.json \
  --image-root /path/to/ImageNet-21k
```

### Expected Directory Layout for `train/sft/configs/gar_v2.yaml`

Place or symlink the reconstructed annotation JSONs under `data/GAR-v2-Data/`:

```text
data/GAR-v2-Data/
  dam_audited_862k.json
  fine_grained_audited_280k.json
  relation_caption.json
  relation_qa.json
  mirror_qa.json
  vcr_mcq.json
  osprey_qa.json
```

Each GAR-v2 JSON file is a list of records in standard GAR conversation format:

```json
{
  "image": "coco/train2017/000000060155.jpg",
  "conversations": [
    {"from": "human", "value": "What is <Prompt0> pointing at?"},
    {"from": "gpt", "value": "..."}
  ],
  "mask_rle": [
    {"size": [480, 640], "counts": "..."}
  ]
}
```

Single-region caption files may store `mask_rle` as a single COCO RLE dict; multi-region files store a list ordered to match `<Prompt0>`, `<Prompt1>`, ....

---

## 2. GAR-Lite Distillation Pool (90K Prompts)

GAR-Lite uses **90,000 prompts** (60K regional + 30K general) across both Stage-1 Cold-Start SFT and Stage-2 Dual-Teacher OPD:

- **Regional stream (60,000 prompts)**: Sampled from the GAR-v2 regional pool — 30,000 single-region detailed captions (`caption_dam`) and 30,000 multi-region reasoning prompts (`relation`: 16,364, `mcq`: 8,182, `mirror_qa`: 5,454).
- **General stream (30,000 prompts)**: Stratified subset of **Honey-Data-15M** (`seed=42`) following five capability buckets:
  - `ocr_doc_chart` (30%: DocVQA, TextVQA, InfoVQA, OCR-VQA, ScreenQA, ChartQA, DVQA, FigureQA, ArxivQA, Rendered_Text, ArXiv_OCR, TextOCR)
  - `reasoning` (30%: Geo170K, GeoQA+, Geometry3K, AI2D, MathV360K_TQA, CoSyn_Math, GeomVerse, ScienceQA)
  - `general_vqa` (25%: GQA, A-OKVQA, ALLaVA, COCO, Cambrian, LLaVA-Instruct-300k)
  - `text` (10%: MetaMathQA)
  - `hallucination` (5%: IDK)

### Preparing Stage-1 Cold-Start SFT & Stage-2 OPD Data

1. **Stage-1 Cold-Start SFT** (`train/sft/configs/gar_lite.yaml`): Generate offline greedy responses on the 90K prompt pool using the frozen GAR-v2 teacher (regional prompts) and Qwen3.5 teacher (general prompts), then prepare Crop50 candidates:
   ```bash
   python train/sft/data/prepare_crop50_sft.py --help
   ```
2. **Stage-2 Dual-Teacher OPD** (`train/opd/configs/mopd.yaml`): Mix the prepared 60K regional Parquet and 30K general Parquet into exact `[8, 8, 8]` batches (caption, other region, general):
   ```bash
   python -m train.opd.data.prepare \
     --region /path/to/prepared-region60k.parquet \
     --general /path/to/prepared-general30k.parquet \
     --output data/GAR-Lite-OPD-90K
   ```

See [train/opd/docs/data.md](train/opd/docs/data.md) for the exact Parquet column contract enforced by `train.opd.preflight`.

---

## 3. Upstream Image Sources

All images remain at their original upstream distributions:
- **DAM-1.5M**: COCOStuff, LVIS, SA-1B, OpenImages, Mapillary, PACO (via Describe-Anything Dataset).
- **Fine-Grained-456K**: ImageNet-21K.
- **GAR-v1 Relation / Mirror & Osprey-QA**: COCO `train2017` and RGBD-Mirror.
- **VCR**: VCR movie frames (`vcr1images`).
- **General 30K**: Honey-Data-15M upstream image shards.
