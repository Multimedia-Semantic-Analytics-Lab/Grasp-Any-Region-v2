# Prepared record contract

Parquet rows must preserve the teacher's original protocol. The data mixer
validates and interleaves existing records; it does not infer masks, rewrite
ROI token IDs or generate teacher labels from SFT answers.

| Field | Student / teacher meaning |
| --- | --- |
| `data_source` | `region` routes to GAR; `wholeimage` routes to Qwen |
| `prompt` | List of `{role, content}` string messages, system/user only, with `<image>` placeholders |
| `images` | List of `{image, min_pixels, max_pixels}`; files in placeholder order |
| `extra_info.pool` | `caption`/`caption_dam`/`region_caption` identifies the caption pool; other region names form the second pool |
| `reward_model.ground_truth` | Empty string; supervision is online teacher probability |
| `teacher_prompt` | Region-only JSON chat messages in the GAR teacher's own mask/ROI protocol |
| `teacher_image` | Region-only path to the original image |
| `gar_mask_mode` | `region_rle` for GAR region records, empty for general records |
| `gar_mask_rle` | JSON mask payload expected by the GAR checkpoint's remote code |
| `bboxes` | JSON object mapping **teacher ROI token IDs** to normalized `[x1,y1,x2,y2]` in [0,1000] |
| `crop_candidates` | JSON list `{region: "Prompt0", path: "/path/crop.png"}`; empty for general |
| `crop_force` | -1 samples crop50; 0/1 force a branch for protocol/debug checks |

Store JSON fields as strings consistently across files. Shared nested columns
must have consistent types; the mixer rejects schema conversion that changes a
source field. Keep stable sample IDs in `extra_info` for provenance. The prepared
order encodes global batches and must be retained by the loader.

For a caption record the base student message is:

```text
<image>
Write a detailed caption for the region <Prompt0>:<bbox>[0, 648, 1000, 997]</bbox>.
```

With crop50 selected, the student receives:

```text
Original image:
<image>
Write a detailed caption for the region <Prompt0>:<bbox>[0, 648, 1000, 997]</bbox>.
Crop of <Prompt0> from the original image:
<image>
```

For detail/relation records, retain the base bbox prompt and put every region's
crop into `crop_candidates`. A single coin flip adds all those crops:

```text
Original image:
<image>
Describe <Prompt0>:<bbox>[712, 238, 810, 400]</bbox> in detail, including the relationship with <Prompt1>:<bbox>[312, 303, 733, 748]</bbox>.
Crop of <Prompt0> from the original image:
<image>
Crop of <Prompt1> from the original image:
<image>
```

Crop image budgets are min_pixels4096/max_pixels4456448, matching the established
student augmentation. The teacher prefix and original mask/ROI image are unchanged
by this augmentation. GAR expert VQA prefixes may differ from student bbox prompts;
copy them from the teacher's training/deployment protocol rather than inventing a
universal teacher template. Preflight checks their tokenizer ROI IDs. General
records keep their original multi-image prompts and carry no GAR-specific fields.

Preflight rejects assistant messages in prefixes and nonempty task answers. It
checks JSON/prefix/image alignment, files and exact batch ratios. Mask decoding
and feature replay remain the GAR checkpoint's responsibility at serving time.
