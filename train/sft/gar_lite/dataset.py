"""GAR-Lite SFT data: raw region/whole-image sources and prepared teacher rows.

The YAML ENV block selects bbox, crop, bbox_crop, or mixed input. Crop mode
retains the original image and region labels but omits bbox coordinates.
Assistant answers are never rewritten.
"""

import bisect
from copy import deepcopy
from pathlib import Path
import math
import io
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pycocotools.mask as mask_util
import yaml
from PIL import Image


# ---- bbox coordinate config -------------------------------------------------
# Coordinates are normalized to [0, BBOX_COORD_SCALE] integers so the numbers are
# independent of image resolution (a common Qwen grounding convention).
BBOX_COORD_SCALE = 1000

_PROMPT_RE = re.compile(r"<Prompt(\d+)>")


# ---- DAM single-region instruction pool (region referred to as <Prompt0>) ---
# Each makes explicit that <Prompt0> is the region (its box is given inline) and
# asks for a detailed description. One is sampled per DAM row.
DAM_REGION_PROMPT_LIST = [
    "Describe {region} in detail.",
    "Provide a detailed description of the region {region}.",
    "Describe the region {region} comprehensively.",
    "Give a detailed and comprehensive description of {region}.",
    "Look at the region {region} and describe it in detail.",
    "What is in the region {region}? Describe it in detail.",
    "Describe everything about the region {region} in detail.",
    "Write a detailed caption for the region {region}.",
]

# ---- Whole-image caption instruction pool ---------
WHOLE_IMAGE_PROMPT_LIST = [
    "Describe this image in detail.",
    "Describe the image in detail.",
    "Analyze the image in a comprehensive and detailed manner.",
    "Provide a detailed description of the image.",
    "Give a comprehensive and detailed caption of this image.",
    "Describe everything you see in this image in detail.",
    "Write a detailed caption for this image.",
    "Explain what is shown in this image in detail.",
    "Provide a thorough and detailed description of the image.",
    "Describe the content of this image comprehensively.",
    "What does this image show? Describe it in detail.",
    "Caption this image with detailed and comprehensive descriptions.",
]


def _sample_dam_region_prompt() -> str:
    return random.choice(DAM_REGION_PROMPT_LIST)


def _sample_whole_image_prompt() -> str:
    return random.choice(WHOLE_IMAGE_PROMPT_LIST)


# ---- image / entry helpers --------------


def _load_image(image_data: Any) -> Optional[Image.Image]:
    """Best-effort decode. Any unreadable / corrupt / missing image returns
    ``None`` instead of raising, so a single bad row cannot abort the epoch."""
    if image_data is None:
        return None
    try:
        if isinstance(image_data, Image.Image):
            return image_data.convert("RGB")
        if isinstance(image_data, (bytes, bytearray, memoryview)):
            return Image.open(io.BytesIO(bytes(image_data))).convert("RGB")
        if isinstance(image_data, dict) and "bytes" in image_data:
            return Image.open(io.BytesIO(bytes(image_data["bytes"]))).convert("RGB")
        if isinstance(image_data, str):
            return Image.open(image_data).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - a bad image must not abort the epoch
        ident = image_data if isinstance(image_data, str) else f"<{type(image_data).__name__}>"
        print(f"[gar-lite][image] SKIP unreadable image {ident}: {type(exc).__name__}: {exc}")
        return None
    return None


def _extract_image_cell(cell: Any) -> Any:
    if cell is None:
        return None
    try:
        seq = list(cell)
    except TypeError:
        seq = [cell]
    if not seq:
        return None
    return seq[0]


def _entry_data_file(entry: Any) -> Tuple[Optional[str], Optional[int]]:
    if isinstance(entry, str):
        return entry, None
    if not isinstance(entry, dict):
        return None, None
    data_file = (
        entry.get("data_file")
        or entry.get("jsonl_path")
        or entry.get("jsonl_file")
        or entry.get("path")
        or entry.get("file")
    )
    return data_file, entry.get("num_samples")


def _iter_yaml_shards(plan: Any):
    """Yield ``(path, optional_num_samples)`` from a Honey-style plan."""
    if isinstance(plan, list):
        for entry in plan:
            path, cap = _entry_data_file(entry)
            if path:
                yield path, cap
        return
    if not isinstance(plan, dict):
        return
    flat_keys = {"jsonl_paths", "jsonl_files", "data_files", "files", "paths"}
    for key in flat_keys:
        entries = plan.get(key)
        if isinstance(entries, list):
            for entry in entries:
                path, cap = _entry_data_file(entry)
                if path:
                    yield path, cap
    for bucket, configs in plan.items():
        if bucket in flat_keys:
            continue
        if isinstance(configs, list):
            for entry in configs:
                path, cap = _entry_data_file(entry)
                if path:
                    yield path, cap
            continue
        if not isinstance(configs, dict):
            continue
        for _config, entries in configs.items():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                path, cap = _entry_data_file(entry)
                if path:
                    yield path, cap


# ---- mask -> bbox helpers ---------------------------------------------------


def _bbox_from_mask(mask: np.ndarray, width: int, height: int, pad: int) -> Optional[Tuple[int, int, int, int]]:
    """Integer pixel bbox (x1, y1, x2, y2) enclosing the mask, optional padding,
    clamped to the image. ``None`` for an empty mask."""
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    x1 = max(0, int(x_min) - pad)
    y1 = max(0, int(y_min) - pad)
    x2 = min(width - 1, int(x_max) + pad)
    y2 = min(height - 1, int(y_max) + pad)
    if x2 < x1 or y2 < y1:
        return None
    return x1, y1, x2, y2


def _decode_mask_i(mask_rle: Any, index: int) -> Optional[np.ndarray]:
    """Decode the i-th mask of a ``mask_rle`` (dict = single region at i==0,
    or list of dicts)."""
    if mask_rle is None:
        return None
    if isinstance(mask_rle, dict):
        return np.asarray(mask_util.decode(mask_rle), dtype=np.uint8) if index == 0 else None
    if isinstance(mask_rle, list) and 0 <= index < len(mask_rle):
        return np.asarray(mask_util.decode(mask_rle[index]), dtype=np.uint8)
    return None


def _mask_len(mask_rle: Any) -> int:
    if isinstance(mask_rle, dict):
        return 1
    if isinstance(mask_rle, list):
        return len(mask_rle)
    return 0


def _normalize_bbox(bbox: Tuple[int, int, int, int], width: int, height: int) -> Tuple[int, int, int, int]:
    """Scale a pixel bbox to the 0-BBOX_COORD_SCALE integer range."""
    x1, y1, x2, y2 = bbox
    sx = BBOX_COORD_SCALE / max(1, width)
    sy = BBOX_COORD_SCALE / max(1, height)
    nx1 = int(round(x1 * sx))
    ny1 = int(round(y1 * sy))
    nx2 = int(round(x2 * sx))
    ny2 = int(round(y2 * sy))
    clamp = lambda v: max(0, min(BBOX_COORD_SCALE, v))  # noqa: E731
    return clamp(nx1), clamp(ny1), clamp(nx2), clamp(ny2)


def _bbox_tag(prompt_id: int, nbbox: Tuple[int, int, int, int]) -> str:
    x1, y1, x2, y2 = nbbox
    return f"<Prompt{prompt_id}>:<bbox>[{x1}, {y1}, {x2}, {y2}]</bbox>"


def _inject_first_occurrence(text: str, prompt_id: int, nbbox: Tuple[int, int, int, int]) -> str:
    """Replace ONLY the first ``<PromptN>`` in ``text`` with its
    ``<PromptN>:<bbox>[...]</bbox>`` form; leave later occurrences bare."""
    return re.sub(rf"<Prompt{prompt_id}>", _bbox_tag(prompt_id, nbbox), text, count=1)


# ---- lazy region source (DAM / Relation json) -------------------------------


class _RegionJsonSource:
    """Lazy sequence over one DAM/GAR-schema ``.json`` list.

    Each element is ``{"image", "conversations", "mask_rle"}``. The heavy
    image/mask decode happens later in the dataset ``__getitem__``.
    """

    def __init__(self, path: str) -> None:
        self.source_path = path
        with open(path, "r", encoding="utf-8") as f:
            self._rows = json.load(f)
        if not isinstance(self._rows, list):
            raise ValueError(f"Region json must be a list of samples: {path}")

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self._rows[int(index)]
        return {
            "image": row.get("image"),
            "conversations": [dict(c) for c in row.get("conversations", [])],
            "mask_rle": row.get("mask_rle"),
            "source_path": self.source_path,
        }


# ---- lazy whole-image source (jsonl generated captions) ---------------------


class _JsonlCaptionSource:
    """Lazy reader for generated whole-image caption jsonl shards (no mask)."""

    def __init__(self, shards: Sequence[Tuple[str, Optional[int]]]) -> None:
        import pyarrow.parquet as pq

        self._pq = pq
        self._paths: List[str] = []
        self._offsets: List[List[int]] = []
        self._cum_rows: List[int] = [0]
        self._parquet_cache_key: Optional[Tuple[str, int, str]] = None
        self._parquet_cache_table = None
        self._parquet_files: Dict[str, Any] = {}

        for path, cap in shards:
            if not os.path.exists(path):
                print(f"[gar-lite][jsonl] MISSING shard, skipping: {path}")
                continue
            offsets: List[int] = []
            with open(path, "rb") as f:
                while True:
                    pos = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if line.strip():
                        offsets.append(pos)
                    if cap is not None and cap > 0 and len(offsets) >= int(cap):
                        break
            if not offsets:
                continue
            self._paths.append(path)
            self._offsets.append(offsets)
            self._cum_rows.append(self._cum_rows[-1] + len(offsets))

        self._total = self._cum_rows[-1]
        if self._total == 0:
            raise ValueError("No usable jsonl rows found for the given plan.")

    def __len__(self) -> int:
        return self._total

    def _locate(self, index: int) -> Tuple[int, int]:
        if index < 0 or index >= self._total:
            raise IndexError(index)
        shard_idx = bisect.bisect_right(self._cum_rows, index) - 1
        return shard_idx, index - self._cum_rows[shard_idx]

    def _read_row(self, shard_idx: int, local_idx: int) -> Optional[Dict[str, Any]]:
        path = self._paths[shard_idx]
        try:
            with open(path, "rb") as f:
                f.seek(self._offsets[shard_idx][local_idx])
                raw = f.readline()
            return json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            print(
                f"[gar-lite][jsonl] SKIP unreadable row shard={path} "
                f"local_idx={local_idx}: {type(exc).__name__}: {exc}"
            )
            return None

    def _parquet_file(self, path: str):
        parquet_file = self._parquet_files.get(path)
        if parquet_file is None:
            parquet_file = self._pq.ParquetFile(path)
            self._parquet_files[path] = parquet_file
        return parquet_file

    def _load_parquet_image(self, path: str, row_idx: int, image_column: str) -> Any:
        parquet_file = self._parquet_file(path)
        remaining = int(row_idx)
        for row_group_idx in range(parquet_file.num_row_groups):
            row_count = parquet_file.metadata.row_group(row_group_idx).num_rows
            if remaining >= row_count:
                remaining -= row_count
                continue
            cache_key = (path, row_group_idx, image_column)
            if self._parquet_cache_key != cache_key:
                self._parquet_cache_table = parquet_file.read_row_group(row_group_idx, columns=[image_column])
                self._parquet_cache_key = cache_key
            cell = self._parquet_cache_table.column(image_column)[remaining].as_py()
            return _extract_image_cell(cell)
        raise IndexError(f"row_idx {row_idx} out of range for parquet shard: {path}")

    def __getitem__(self, index: int) -> Optional[Dict[str, Any]]:
        shard_idx, local_idx = self._locate(int(index))
        row = self._read_row(shard_idx, local_idx)
        if row is None:
            return None
        caption = row.get("caption") or row.get("response") or row.get("text")
        if not caption:
            return None
        image_data = row.get("image")
        if image_data is None and row.get("data_file") is not None and row.get("row_idx") is not None:
            image_data = self._load_parquet_image(
                row["data_file"], int(row["row_idx"]), row.get("image_column", "images")
            )
        prompt = (row.get("prompt") or "").strip()
        human_value = f"<image>\n{prompt}" if prompt else "<image>\n"
        return {
            "image": image_data,
            "conversations": [
                {"from": "human", "value": human_value},
                {"from": "gpt", "value": caption},
            ],
            "mask_rle": None,
        }


# ---- lazy parquet whole-image source (Honey/COYO schema) --------------------


class _ParquetSource:
    """Lazy view over parquet shards (GAR schema, no mask)."""

    def __init__(self, shards: Sequence[Tuple[str, Optional[int]]], image_column: str = "images") -> None:
        import pyarrow.parquet as pq

        self._pq = pq
        self._image_column = image_column
        self._shard_paths: List[str] = []
        self._shard_caps: List[Optional[int]] = []
        self._cum_rows: List[int] = [0]
        self._cache_idx: Optional[int] = None
        self._cache_df = None

        for path, cap in shards:
            if not os.path.exists(path):
                print(f"[gar-lite][parquet] MISSING shard, skipping: {path}")
                continue
            n_rows = pq.ParquetFile(path).metadata.num_rows
            if cap is not None and cap > 0:
                n_rows = min(n_rows, int(cap))
            if n_rows <= 0:
                continue
            self._shard_paths.append(path)
            self._shard_caps.append(cap)
            self._cum_rows.append(self._cum_rows[-1] + n_rows)

        self._total = self._cum_rows[-1]
        if self._total == 0:
            raise ValueError("No usable parquet rows found for the given plan.")

    def __len__(self) -> int:
        return self._total

    def _locate(self, index: int) -> Tuple[int, int]:
        if index < 0 or index >= self._total:
            raise IndexError(index)
        shard_idx = bisect.bisect_right(self._cum_rows, index) - 1
        return shard_idx, index - self._cum_rows[shard_idx]

    def _load_shard(self, shard_idx: int):
        if self._cache_idx == shard_idx:
            return self._cache_df
        path = self._shard_paths[shard_idx]
        table = self._pq.read_table(path, columns=["conversations", self._image_column])
        df = table.to_pandas()
        cap = self._shard_caps[shard_idx]
        if cap is not None and cap > 0 and len(df) > cap:
            df = df.iloc[: int(cap)]
        self._cache_idx = shard_idx
        self._cache_df = df
        return df

    def __getitem__(self, index: int) -> Dict[str, Any]:
        shard_idx, local_idx = self._locate(int(index))
        df = self._load_shard(shard_idx)
        row = df.iloc[local_idx]
        conversations = [dict(conv) for conv in list(row["conversations"])]
        return {
            "image": _extract_image_cell(row[self._image_column]),
            "conversations": conversations,
            "mask_rle": None,
        }


def _build_source(path: str, cap: Optional[int]):
    """Turn a single data path into a lazy source. Region ``.json`` -> region
    source; ``.yaml`` plans / ``.jsonl`` / ``.parquet`` -> whole-image sources."""
    if path.endswith(".json"):
        return _RegionJsonSource(path)
    if path.endswith((".yaml", ".yml")):
        with open(path, "r", encoding="utf-8") as f:
            plan = yaml.safe_load(f)
        shards = list(_iter_yaml_shards(plan))
        if not shards:
            raise ValueError(f"No data files found in YAML: {path}")
        suffixes = {os.path.splitext(p)[1].lower() for p, _c in shards}
        if suffixes <= {".jsonl"}:
            return _JsonlCaptionSource(shards)
        if suffixes <= {".parquet"}:
            return _ParquetSource(shards)
        raise ValueError(f"YAML must contain only jsonl or only parquet files: {path}")
    if path.endswith(".jsonl"):
        return _JsonlCaptionSource([(path, cap)])
    if path.endswith(".parquet"):
        return _ParquetSource([(path, cap)])
    raise ValueError(f"Unsupported data entry (expect .json/.yaml/.jsonl/.parquet): {path}")


class RawRegionDataset:
    """Lazy raw sources converted to the same region protocol as prepared rows."""

    def __init__(
        self,
        pano_jsons: Sequence[str],
        *,
        mode: str = "mixed",
        bbox_pad: int = 0,
        keep_prompt: bool = False,
        caption_crop_probability: float = 0.0,
        region_crop_probability: float = 0.0,
        max_refetch: int = 64,
        index_map: Optional[Sequence[int]] = None,
        _sources=None,
        _lengths=None,
    ) -> None:
        self.mode = validate_mode(mode)
        self.pano_jsons = list(pano_jsons)
        self.bbox_pad = int(bbox_pad)
        if self.bbox_pad < 0:
            raise ValueError("bbox_pad must be nonnegative")
        self.keep_prompt = keep_prompt
        self.caption_crop_probability = validate_crop_probability(caption_crop_probability)
        self.region_crop_probability = validate_crop_probability(region_crop_probability)
        self._max_refetch = int(max_refetch)
        self._index_map = list(index_map) if index_map is not None else None

        if _sources is not None and _lengths is not None:
            self._sources = _sources
            self._lengths = _lengths
        else:
            self._sources, self._lengths = self._build_sources()
        self._cum = [0]
        for length in self._lengths:
            self._cum.append(self._cum[-1] + length)
        self._total = self._cum[-1]
        if self._total == 0:
            raise ValueError("No usable rows found for QWEN35_LITE_DATA.")

    def _build_sources(self):
        sources, lengths = [], []
        for path in self.pano_jsons:
            src = _build_source(path, None)
            sources.append(src)
            lengths.append(len(src))
        return sources, lengths

    def __len__(self) -> int:
        if self._index_map is not None:
            return len(self._index_map)
        return self._total

    def _resolve(self, idx: int) -> int:
        idx = int(idx)
        if self._index_map is not None:
            idx = self._index_map[idx]
        return idx

    def _locate(self, index: int) -> Tuple[int, int]:
        src_idx = bisect.bisect_right(self._cum, index) - 1
        return src_idx, index - self._cum[src_idx]

    # -- bbox injection ------------------------------------------------------

    def _region_bboxes(self, mask_rle: Any, width: int, height: int) -> Dict[int, Tuple[int, int, int, int]]:
        """Map each region index -> its normalized (0-1000) bbox. Skips regions
        with an empty/degenerate mask."""
        return {i: _normalize_bbox(box, width, height)
                for i, box in self._region_pixel_bboxes(mask_rle, width, height).items()}

    def _region_pixel_bboxes(self, mask_rle, width, height):
        out = {}
        for i in range(_mask_len(mask_rle)):
            mask = _decode_mask_i(mask_rle, i)
            if mask is None:
                continue
            if mask.shape[:2] != (height, width):
                mask = np.asarray(
                    Image.fromarray(mask).resize((width, height), Image.NEAREST), dtype=np.uint8
                )
            bbox = _bbox_from_mask(mask, width, height, self.bbox_pad)
            if bbox is None:
                continue
            out[i] = bbox
        return out

    def _inject_human_bboxes(self, text: str, bboxes: Dict[int, Tuple[int, int, int, int]]) -> str:
        """For every placeholder that appears in ``text``, replace its FIRST
        occurrence with the bbox form. Placeholders without a valid bbox are left
        bare."""
        ids_in_text = sorted({int(m) for m in _PROMPT_RE.findall(text)})
        for pid in ids_in_text:
            nbbox = bboxes.get(pid)
            if nbbox is not None:
                text = _inject_first_occurrence(text, pid, nbbox)
        return text

    # -- row -> sample -------------------------------------------------------

    def _row_to_sample(self, row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        try:
            return self._row_to_sample_inner(row)
        except Exception as exc:  # noqa: BLE001 - a bad row must not abort the epoch
            print(f"[gar-lite][row] SKIP unprocessable row: {type(exc).__name__}: {exc}")
            return None

    def _row_to_sample_inner(self, row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if row is None:
            return None
        image = _load_image(row.get("image"))
        if image is None or image.width < 10 or image.height < 10:
            return None

        conversations = row.get("conversations", [])
        human_raw = None
        gpt_raw = None
        for conv in conversations:
            if conv.get("from") == "human" and human_raw is None:
                human_raw = conv.get("value")
            elif conv.get("from") == "gpt" and gpt_raw is None:
                gpt_raw = conv.get("value")
        if not gpt_raw:
            return None

        mask_rle = row.get("mask_rle")
        n_regions = _mask_len(mask_rle)

        if n_regions == 0:
            # No-mask whole-image caption sample.
            prompt = self._whole_image_prompt(conversations)
            return {
                "messages": [
                    {"role": "user", "content": "<image>\n" + prompt},
                    {"role": "assistant", "content": gpt_raw},
                ],
                "images": [image],
            }

        pixel_boxes = self._region_pixel_bboxes(mask_rle, image.width, image.height)
        bboxes = {i: _normalize_bbox(box, image.width, image.height) for i, box in pixel_boxes.items()}
        if not bboxes:
            return None

        # Strip any leading <image> markers the source may carry; we add exactly one.
        human_text = (human_raw or "").replace("<image>", "").strip()

        if "<Prompt" in human_text:
            # Relation MCQ / QA: inject bbox on first mention of each placeholder.
            user_body = self._inject_human_bboxes(human_text, bboxes)
        else:
            # DAM single-region: no placeholder in text -> build a <Prompt0> ref.
            nbbox0 = bboxes.get(0)
            if nbbox0 is None:
                return None
            region_ref = _bbox_tag(0, nbbox0)
            user_body = _sample_dam_region_prompt().format(region=region_ref)

        sample = {
            "messages": [
                {"role": "user", "content": "<image>\n" + user_body},
                {"role": "assistant", "content": gpt_raw},
            ],
            "images": [image],
        }
        referenced = sorted({int(i) for i in _PROMPT_RE.findall(user_body)})
        if any(i not in pixel_boxes for i in referenced):
            raise ValueError("A referenced region has no valid mask/bbox")
        sample['metadata'] = {'pool': 'caption_dam' if '<Prompt' not in human_text else 'region'}
        sample['crop_candidates'] = [
            {'region': f'Prompt{i}', 'image': image, 'pixel_box_exclusive':
             [pixel_boxes[i][0], pixel_boxes[i][1], pixel_boxes[i][2] + 1, pixel_boxes[i][3] + 1]}
            for i in referenced
        ]
        return sample_region_row(sample, self.mode, self.caption_crop_probability,
                                 self.region_crop_probability)

    def _whole_image_prompt(self, conversations: List[Dict[str, Any]]) -> str:
        if self.keep_prompt:
            for conv in conversations:
                if conv.get("from") == "human":
                    explicit = (conv.get("value", "") or "").replace("<image>", "").strip()
                    if explicit:
                        return explicit
                    break
        return _sample_whole_image_prompt()

    def __getitem__(self, idx):
        if isinstance(idx, str):
            raise KeyError(idx)
        real = self._resolve(idx)
        src_idx, local_idx = self._locate(real)
        try:
            row = self._sources[src_idx][local_idx]
        except Exception:  # noqa: BLE001 - a bad row must not abort the epoch
            row = None
        sample = self._row_to_sample(row)
        if sample is not None:
            return sample
        for _ in range(self._max_refetch):
            rnd = self._resolve(random.randrange(len(self)))
            src_idx, local_idx = self._locate(rnd)
            try:
                row = self._sources[src_idx][local_idx]
            except Exception:  # noqa: BLE001
                row = None
            sample = self._row_to_sample(row)
            if sample is not None:
                return sample
        raise RuntimeError("Failed to fetch a valid Qwen3.5 bbox sample")

    def select(self, indices):
        indices = [int(i) for i in indices]
        if self._index_map is not None:
            indices = [self._index_map[i] for i in indices]
        return RawRegionDataset(
            self.pano_jsons,
            mode=self.mode,
            bbox_pad=self.bbox_pad,
            keep_prompt=self.keep_prompt,
            caption_crop_probability=self.caption_crop_probability,
            region_crop_probability=self.region_crop_probability,
            max_refetch=self._max_refetch,
            index_map=indices,
            _sources=self._sources,
            _lengths=self._lengths,
        )

    def shuffle(self, seed=None, buffer_size=None, **kwargs):
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(self)).tolist()
        if self._index_map is not None:
            indices = [self._index_map[i] for i in perm]
        else:
            indices = perm
        return RawRegionDataset(
            self.pano_jsons,
            mode=self.mode,
            bbox_pad=self.bbox_pad,
            keep_prompt=self.keep_prompt,
            caption_crop_probability=self.caption_crop_probability,
            region_crop_probability=self.region_crop_probability,
            max_refetch=self._max_refetch,
            index_map=indices,
            _sources=self._sources,
            _lengths=self._lengths,
        )

    def add_column(self, name, column):
        return self

    def map(self, *args, **kwargs):
        return self

    @property
    def column_names(self):
        return []


def validate_crop_probability(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'Crop probability must be finite and between 0 and 1, got {value}')
    return value


def validate_mode(value):
    if value not in {'bbox', 'crop', 'bbox_crop', 'mixed'}:
        raise ValueError('QWEN35_LITE_INPUT_MODE must be bbox, crop, bbox_crop, or mixed')
    return value


_BBOX_RE = re.compile(r'(<Prompt\d+>)\s*:\s*<bbox>\s*\[[^\]]+\]\s*</bbox>')


def sample_region_row(row, mode, caption_probability, region_probability):
    """Select one crop branch per read; preserve all assistant turns verbatim."""
    result = dict(row)
    result['messages'] = deepcopy(row['messages'])
    result['images'] = list(row['images'])
    result['metadata'] = dict(row.get('metadata', {}))
    candidates = result.pop('crop_candidates', [])
    # Cached image metadata belongs to the base row and can become stale after sampling.
    result.pop('image_metadata', None)
    users = [m for m in result['messages'] if m['role'] == 'user']
    if not users or any(not isinstance(m['content'], str) for m in users):
        raise ValueError('Prepared rows require string user messages')
    user_text = '\n'.join(m['content'] for m in users)
    referenced = set(_PROMPT_RE.findall(user_text))
    regional = bool(referenced or candidates)
    if len(result['images']) != 1 or user_text.count('<image>') != 1:
        raise ValueError('Expected one original image; prepare base rows with separate crop_candidates first')
    if not regional:
        result['metadata']['crop_provided'] = False
        return result
    probability = caption_probability if result['metadata'].get('pool') == 'caption_dam' else region_probability
    use_crop = mode in {'crop', 'bbox_crop'} or (mode == 'mixed' and random.random() < probability)
    if use_crop:
        labels = {str(c['region']).strip('<>') for c in candidates}
        if not candidates or any(f'Prompt{i}' not in labels for i in referenced):
            raise ValueError('Crop mode requires crop_candidates for every referenced region')
        if mode == 'crop':
            for message in users:
                message['content'] = _BBOX_RE.sub(r'\1', message['content'])
        message = users[0]
        message['content'] = message['content'].replace('<image>', 'Original image:\n<image>', 1)
        for candidate in candidates:
            label = str(candidate['region']).strip('<>')
            if candidate.get('path'):
                crop = candidate['path']
            else:
                crop = candidate['image'].crop(tuple(candidate['pixel_box_exclusive']))
            result['images'].append(crop)
            message['content'] += f'\nCrop of <{label}> from the original image:\n<image>'
    result['metadata']['crop_provided'] = use_crop
    if sum(m['content'].count('<image>') for m in result['messages']) != len(result['images']):
        raise ValueError('Image markers and images do not match')
    return result


class PreparedDataset:
    """Lazy crop sampling over teacher JSONL rows, without changing their targets."""

    def __init__(self, rows, *, mode='mixed', caption_probability=0.5,
                 region_probability=0.0, indices=None):
        self.rows = rows
        self.mode = validate_mode(mode)
        self.caption_probability = validate_crop_probability(caption_probability)
        self.region_probability = validate_crop_probability(region_probability)
        self.indices = list(range(len(rows))) if indices is None else list(indices)
        if not rows:
            raise ValueError('Prepared dataset is empty')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, str):
            raise KeyError(index)
        return sample_region_row(self.rows[self.indices[index]], self.mode,
                                 self.caption_probability, self.region_probability)

    def select(self, indices):
        return PreparedDataset(self.rows, mode=self.mode,
                               caption_probability=self.caption_probability,
                               region_probability=self.region_probability,
                               indices=[self.indices[int(i)] for i in indices])

    def shuffle(self, seed=None, **kwargs):
        return self.select(np.random.RandomState(seed).permutation(len(self)))

    def add_column(self, name, column):
        return self

    def map(self, *args, **kwargs):
        return self

    @property
    def column_names(self):
        return []


def build_dataset_from_env():
    """One YAML ENV contract for raw sources and precomputed teacher rows."""
    spec = os.environ.get('QWEN35_LITE_DATA', '').strip()
    if not spec:
        raise ValueError('Set QWEN35_LITE_DATA in the YAML ENV block')
    mode = validate_mode(os.environ.get('QWEN35_LITE_INPUT_MODE', 'mixed'))
    caption_p = validate_crop_probability(os.environ.get('QWEN35_LITE_CAPTION_CROP_PROBABILITY', '0.5'))
    region_p = validate_crop_probability(os.environ.get('QWEN35_LITE_REGION_CROP_PROBABILITY', '0.0'))
    data_format = os.environ.get('QWEN35_LITE_DATA_FORMAT', 'prepared')
    if data_format == 'raw':
        return RawRegionDataset(
            [p.strip() for p in spec.split(',') if p.strip()], mode=mode,
            bbox_pad=int(os.environ.get('QWEN35_LITE_BBOX_PAD', '0')),
            keep_prompt=os.environ.get('QWEN35_LITE_KEEP_PROMPT', '0') == '1',
            caption_crop_probability=caption_p, region_crop_probability=region_p,
        )
    if data_format != 'prepared':
        raise ValueError('QWEN35_LITE_DATA_FORMAT must be raw or prepared')
    path = Path(spec).expanduser()
    if path.is_dir():
        path = path / 'train.jsonl'
    base = path.resolve().parent
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    for row in rows:
        row['images'] = [str(base / p) if isinstance(p, str) and not Path(p).is_absolute() else p
                         for p in row['images']]
        for candidate in row.get('crop_candidates', []):
            if candidate.get('path') and not Path(candidate['path']).is_absolute():
                candidate['path'] = str(base / candidate['path'])
    return PreparedDataset(rows, mode=mode, caption_probability=caption_p,
                           region_probability=region_p)
