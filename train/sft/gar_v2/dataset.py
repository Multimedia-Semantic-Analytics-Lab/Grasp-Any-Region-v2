import base64
import copy
import io
import bisect
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pycocotools.mask as mask_util
import torch
import yaml
from datasets import load_from_disk
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor
from transformers.image_utils import PILImageResampling

from rope2d import get_rope_index_35

try:
    from qwen_vl_utils import process_vision_info
except Exception as exc:  # pragma: no cover
    process_vision_info = None
    _QWEN_VL_UTILS_ERROR = exc
else:
    _QWEN_VL_UTILS_ERROR = None


IGNORE_INDEX = -100
DEFAULT_MODEL_PATH = "Qwen/Qwen3.5-2B"
UNSUPERVISED_ASSISTANT_PREFIXES = (
    "<think>\n\n</think>\n\n",
    "<think>\n\n</think>\n",
    "<think>\n\n</think>",
)

PROMPT_LIST = [
    "Describe the masked region {prompt_suffix}.",
    "Describe the masked area {prompt_suffix}.",
    "What can you describe about the masked region {prompt_suffix}?",
    "Can you describe the masked region {prompt_suffix}?",
    "Provide an explanation of the masked region {prompt_suffix}.",
    "Depict the masked area {prompt_suffix}.",
    "Portray the masked area {prompt_suffix}.",
    "Describe what the masked region looks like {prompt_suffix}.",
    "Illustrate the masked region {prompt_suffix}.",
    "How would you explain the masked area {prompt_suffix}?",
    "What details can you provide about the masked region {prompt_suffix}?",
    "What does the masked region entail {prompt_suffix}?",
    "How would you illustrate the masked region {prompt_suffix}?",
    "How would you depict the masked area {prompt_suffix}?",
    "How would you portray the masked area {prompt_suffix}?",
    "Give a detailed description of the masked region.",
    "Provide a thorough description of the masked region.",
    "Can you explain the details of the masked area?",
    "Give a detailed account of the masked region.",
    "Describe the masked area comprehensively.",
    "Provide an in-depth description of the masked region.",
    "Explain the specifics of the masked area.",
    "Can you provide a thorough explanation of the masked region?",
    "What are the details of the masked area?",
    "Provide a comprehensive description of the masked area.",
    "What specific details can you provide about the masked region?",
    "Can you give an in-depth account of the masked section?",
    "What are the main characteristics of the masked region?",
    "Give a thorough description of the masked area's details.",
    "Provide detailed information about the masked area.",
]

# Whole-image caption instruction pool. Used for no-mask data (COYO-Recaption
# style rows whose human turn is empty / just "<image>"). One prompt is picked
# at random per sample so the model does not overfit a single instruction.
# Wording is inspired by standard detailed-captioning evaluation prompts
# ("Analyze the image in a comprehensive and detailed manner.",
# "Describe the image in detail."), kept short and
# without any "You are ..." role preamble.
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


def _sample_whole_image_prompt() -> str:
    return random.choice(WHOLE_IMAGE_PROMPT_LIST)


def _load_image(image_data: Any) -> Optional[Image.Image]:
    if image_data is None:
        return None
    if isinstance(image_data, Image.Image):
        return image_data.convert("RGB")
    if isinstance(image_data, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(image_data))).convert("RGB")
    if isinstance(image_data, dict) and "bytes" in image_data:
        return Image.open(io.BytesIO(bytes(image_data["bytes"]))).convert("RGB")
    if isinstance(image_data, str) and image_data.startswith("data:base64,"):
        image_bytes = base64.b64decode(image_data.replace("data:base64,", ""))
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return Image.open(image_data).convert("RGB")


def _extract_image_cell(cell: Any) -> Any:
    """A Honey/COYO parquet `images` cell is a list-like of raw image byte
    blobs (or {"bytes": ...} structs). Return the first usable element in a form
    that ``_load_image`` understands, or ``None``."""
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
    """Yield data paths listed in a dataset YAML.

    Supported forms include Honey-style grouped configs, ``jsonl_paths`` /
    ``jsonl_files`` lists, and plain lists of path strings or entry dicts.
    Each yielded pair is ``(path, optional_num_samples)``.
    """
    if isinstance(plan, list):
        for entry in plan:
            data_file, cap = _entry_data_file(entry)
            if data_file:
                yield data_file, cap
        return
    if not isinstance(plan, dict):
        return

    for key in ("jsonl_paths", "jsonl_files", "data_files", "files", "paths"):
        entries = plan.get(key)
        if isinstance(entries, list):
            for entry in entries:
                data_file, cap = _entry_data_file(entry)
                if data_file:
                    yield data_file, cap

    top_level_file_keys = {"jsonl_paths", "jsonl_files", "data_files", "files", "paths"}
    for _bucket, configs in plan.items():
        if _bucket in top_level_file_keys:
            continue
        if isinstance(configs, list):
            for entry in configs:
                data_file, cap = _entry_data_file(entry)
                if data_file:
                    yield data_file, cap
            continue
        if not isinstance(configs, dict):
            continue
        for _config, entries in configs.items():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                data_file, cap = _entry_data_file(entry)
                if data_file:
                    yield data_file, cap


class _ParquetSource:
    """Sequence-like view over one or more parquet shards that lazily decodes
    rows into the GAR JSON schema (``{"image": ..., "conversations": [...]}``).

    Shards are loaded lazily (only when a row inside them is requested) so that
    a large YAML plan does not force every shard into memory up front.
    """

    def __init__(self, shards: Sequence[Tuple[str, Optional[int]]], image_column: str = "images") -> None:
        import pyarrow.parquet as pq

        self._pq = pq
        self._image_column = image_column
        self._shard_paths: List[str] = []
        self._shard_caps: List[Optional[int]] = []
        self._shard_rows: List[int] = []
        self._cum_rows: List[int] = [0]
        self._cache_idx: Optional[int] = None
        self._cache_df = None

        for path, cap in shards:
            if not os.path.exists(path):
                print(f"[Qwen35GAR][parquet] MISSING shard, skipping: {path}")
                continue
            n_rows = pq.ParquetFile(path).metadata.num_rows
            if cap is not None and cap > 0:
                n_rows = min(n_rows, int(cap))
            if n_rows <= 0:
                continue
            self._shard_paths.append(path)
            self._shard_caps.append(cap)
            self._shard_rows.append(n_rows)
            self._cum_rows.append(self._cum_rows[-1] + n_rows)

        self._total = self._cum_rows[-1]
        if self._total == 0:
            raise ValueError("No usable parquet rows found for the given YAML plan.")

    def __len__(self) -> int:
        return self._total

    def _locate(self, index: int) -> Tuple[int, int]:
        if index < 0 or index >= self._total:
            raise IndexError(index)
        lo, hi = 0, len(self._shard_paths)
        while lo < hi:
            mid = (lo + hi) // 2
            if index < self._cum_rows[mid + 1]:
                hi = mid
            else:
                lo = mid + 1
        return lo, index - self._cum_rows[lo]

    def _load_shard(self, shard_idx: int):
        if self._cache_idx == shard_idx:
            return self._cache_df
        path = self._shard_paths[shard_idx]
        cols = ["conversations", self._image_column]
        table = self._pq.read_table(path, columns=cols)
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
        image_cell = _extract_image_cell(row[self._image_column])
        return {"image": image_cell, "conversations": conversations}


class _JsonlCaptionSource:
    """Lazy reader for generated whole-image caption jsonl shards.

    Each jsonl row is expected to contain a generated ``caption`` and either an
    inline ``image`` value or a pointer back to the source parquet row via
    ``data_file`` + ``row_idx`` + optional ``image_column``. Rows are exposed in
    the same GAR schema used by the rest of this dataset loader.
    """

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
                print(f"[Qwen35GAR][jsonl] MISSING shard, skipping: {path}")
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
            raise ValueError("No usable jsonl rows found for the given YAML plan.")

    def __len__(self) -> int:
        return self._total

    def _locate(self, index: int) -> Tuple[int, int]:
        if index < 0 or index >= self._total:
            raise IndexError(index)
        shard_idx = bisect.bisect_right(self._cum_rows, index) - 1
        return shard_idx, index - self._cum_rows[shard_idx]

    def _read_row(self, shard_idx: int, local_idx: int) -> Dict[str, Any]:
        path = self._paths[shard_idx]
        with open(path, "rb") as f:
            f.seek(self._offsets[shard_idx][local_idx])
            return json.loads(f.readline().decode("utf-8"))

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

    def __getitem__(self, index: int) -> Dict[str, Any]:
        shard_idx, local_idx = self._locate(int(index))
        row = self._read_row(shard_idx, local_idx)
        caption = row.get("caption") or row.get("response") or row.get("text")
        if not caption:
            raise ValueError(f"jsonl row has no caption/response/text field: {self._paths[shard_idx]}:{local_idx}")

        image_data = row.get("image")
        if image_data is None and row.get("data_file") is not None and row.get("row_idx") is not None:
            image_data = self._load_parquet_image(
                row["data_file"],
                int(row["row_idx"]),
                row.get("image_column", "images"),
            )
        prompt = (row.get("prompt") or "").strip()
        human_value = f"<image>\n{prompt}" if prompt else "<image>\n"
        return {
            "image": image_data,
            "__source__": {
                "type": "jsonl",
                "jsonl_path": self._paths[shard_idx],
                "jsonl_local_idx": local_idx,
                "data_file": row.get("data_file"),
                "row_idx": row.get("row_idx"),
                "image_column": row.get("image_column", "images"),
                "id": row.get("id"),
                "prompt_index": row.get("prompt_index"),
            },
            "conversations": [
                {"from": "human", "value": human_value},
                {"from": "gpt", "value": caption},
            ],
        }



def _decode_masks(ann_info: Dict[str, Any], image: Image.Image, n_captions: int) -> Tuple[List[np.ndarray], bool]:
    if ann_info.get("mask_rle") is None:
        masks = [np.ones((image.height, image.width), dtype=np.uint8) for _ in range(n_captions)]
        return masks, False
    mask_rle = ann_info["mask_rle"]
    if isinstance(mask_rle, list):
        masks = [mask_util.decode(rle) for rle in mask_rle]
    elif isinstance(mask_rle, dict):
        masks = [mask_util.decode(mask_rle)]
    else:
        raise TypeError(f"mask_rle should be list or dict, got {type(mask_rle)}")
    return [np.asarray(mask, dtype=np.uint8) for mask in masks], True


def _assistant_labels(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    ids = input_ids[0].tolist()
    assistant_id = tokenizer.convert_tokens_to_ids("assistant")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    prefix_ids = [
        tokenizer.encode(prefix, add_special_tokens=False)
        for prefix in UNSUPERVISED_ASSISTANT_PREFIXES
    ]
    pos = 0
    while pos < len(ids):
        if ids[pos] == assistant_id:
            start = min(pos + 2, len(ids))
            end = start
            while end < len(ids) and ids[end] != im_end_id:
                end += 1
            if end < len(ids):
                labels[0, start : end + 1] = input_ids[0, start : end + 1]
                for prefix in prefix_ids:
                    prefix_end = start + len(prefix)
                    if prefix and ids[start:prefix_end] == prefix:
                        labels[0, start:prefix_end] = IGNORE_INDEX
                        break
                pos = end
        pos += 1
    return labels


def qwen35_preprocess(messages: List[Dict[str, Any]], processor) -> Dict[str, Any]:
    if process_vision_info is None:
        raise ImportError("qwen_vl_utils is required for Qwen3.5 visual preprocessing") from _QWEN_VL_UTILS_ERROR
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    images, videos = process_vision_info(messages, image_patch_size=16)
    inputs = processor(
        text=text,
        images=images,
        videos=videos,
        do_resize=False,
        return_tensors="pt",
        return_dict=True,
    )
    if isinstance(inputs["input_ids"], list):
        inputs["input_ids"] = torch.tensor(inputs["input_ids"]).unsqueeze(0)
    inputs["labels"] = _assistant_labels(inputs["input_ids"], processor.tokenizer)
    return inputs


def qwen35_preprocess_mask(messages: List[Dict[str, Any]], processor) -> Dict[str, Any]:
    """Use the same vision preprocessing without tokenizing the conversation twice."""
    if process_vision_info is None:
        raise ImportError("qwen_vl_utils is required for visual preprocessing") from _QWEN_VL_UTILS_ERROR
    images, videos = process_vision_info(messages, image_patch_size=16)
    if videos is not None:
        raise ValueError("GAR mask preprocessing supports images only")
    return processor.image_processor(images=images, do_resize=False, return_tensors="pt")


class Qwen35GARImageDataset(Dataset):
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    def __init__(
        self,
        pano_jsons: Sequence[str],
        model_path: str = DEFAULT_MODEL_PATH,
        *,
        repeats: int = 1,
        prompt_numbers: int = 5,
        prompt_augmentation: bool = False,
        max_refetch: int = 1000,
        add_special_tokens: bool = True,
        prompt_special_tokens: Optional[bool] = None,
    ) -> None:
        self.pano_jsons = list(pano_jsons)
        self.model_path = model_path
        self.repeats = repeats
        self.prompt_numbers = prompt_numbers
        self.prompt_augmentation = prompt_augmentation
        self._max_refetch = max_refetch
        # Two independent switches for the GAR custom tokens:
        #
        #   * ``add_special_tokens`` controls the <ObjectN> ROI placeholder
        #     tokens. These MUST be real single-id added tokens (special or not)
        #     because the feature-replay path matches on one token id per ROI
        #     slot. Turning special on/off only flips tokenizer metadata
        #     (skip_special_tokens etc.); the ids/embeddings are identical.
        #   * ``prompt_special_tokens`` controls the <PromptN>/<NO_Prompt>
        #     region-reference tokens that appear in the *answer text*. When
        #     True they are registered as special added tokens (single id each,
        #     vocab grows -> the vocab-extended student's distillation setup).
        #     When False they are NOT added to the tokenizer at all: they fall
        #     back to native BPE in the text (splitting into base-Qwen subwords),
        #     which is what a "naked Qwen" student expects and what a
        #     native-vocab teacher must emit so its answer tokenization matches
        #     the naked student position-by-position. Defaults to
        #     ``add_special_tokens`` for backward compatibility.
        #
        # Whichever way <PromptN> goes, the mask pixel-fill values it maps to
        # (0..prompt_numbers) are PLAIN INTEGER CONSTANTS independent of the
        # tokenizer (see self.visual_prompt_ids below), so the mask stream is
        # unaffected by the tokenizer decision.
        self.add_special_tokens = add_special_tokens
        if prompt_special_tokens is None:
            prompt_special_tokens = add_special_tokens
        self.prompt_special_tokens = prompt_special_tokens
        self.roi_token_count = int(os.environ.get("QWEN35_GAR_ROI_OUTPUT_SIZE", "16")) ** 2

        # For "no mask" data (whole-image caption, no mask_rle) the whole image
        # is filled with a single visual-prompt id. This switch controls which:
        #   full  / 1 / prompt0  -> <Prompt0>   (all-1: whole image is a region)  [default]
        #   empty / 0 / noprompt -> <NO_Prompt>  (all-0: whole image is background)
        #   skip                 -> NO mask patch-embedding at all (plain Qwen path):
        #                           the visual_prompt_matrix / global_mask_values are
        #                           dropped so the sample never touches mask_patch_embedding.
        # It ONLY affects no-mask data; masked / <PromptN> samples are unchanged.
        nomask_fill = os.environ.get("QWEN35_GAR_NOMASK_FILL", "full").strip().lower()
        self.nomask_fill_skip = nomask_fill in ("skip", "none", "bare", "plain")
        self.nomask_fill_all_one = nomask_fill in ("full", "1", "prompt0", "prompt_0", "all1")

        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.merge_size = getattr(self.processor.image_processor, "merge_size", 2)
        patch_size = getattr(self.processor.image_processor, "patch_size", 16)
        image_factor = int(patch_size) * int(self.merge_size)
        self.max_pixels = int(os.environ.get("IMAGE_MAX_TOKEN_NUM", "4352")) * image_factor * image_factor
        self.processor_mask = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        if hasattr(self.processor_mask, "image_processor"):
            self.processor_mask.image_processor.resample = PILImageResampling.NEAREST

        self.prompt_tokens = [f"<Prompt{i}>" for i in range(prompt_numbers)] + ["<NO_Prompt>"]
        self.object_tokens = [f"<Object{i}>" for i in range(prompt_numbers)]
        # Token registration is split into two independent decisions but the ADD
        # ORDER must stay <Prompt0..N>, <NO_Prompt>, <Object0..N> so that, in the
        # special-token mode, the teacher's added ids are IDENTICAL to the
        # vocab-extended student's. Preserve this order for existing checkpoints.
        #   * prompt_special_tokens True  -> add <PromptN>/<NO_Prompt> as special
        #     (single id each). False -> DON'T add them; native BPE splits them in
        #     the answer text so a native-vocab teacher matches a naked student.
        #   * <ObjectN> ROI placeholders are ALWAYS added (special flag follows
        #     add_special_tokens) because feature replay needs one id per ROI slot.
        if self.prompt_special_tokens:
            self.processor.tokenizer.add_tokens(self.prompt_tokens, special_tokens=True)
            self.processor_mask.tokenizer.add_tokens(self.prompt_tokens, special_tokens=True)
        self.processor.tokenizer.add_tokens(self.object_tokens, special_tokens=self.add_special_tokens)
        self.processor_mask.tokenizer.add_tokens(self.object_tokens, special_tokens=self.add_special_tokens)

        # Mask pixel-fill values for each region. These are PLAIN CONSTANTS
        # (offset 0..prompt_numbers) used only to paint the visual_prompt_matrix
        # image; they are decoded back by the model's _mask_embeds via the same
        # 0..prompt_numbers scale and are INDEPENDENT of the tokenizer, so they
        # work identically whether or not <PromptN> is a tokenizer token.
        self.visual_prompt_ids = {
            f"<Prompt{i}>": i for i in range(prompt_numbers)
        }
        self.visual_prompt_ids["<NO_Prompt>"] = prompt_numbers
        self.object_token_ids = self.processor.tokenizer.convert_tokens_to_ids(self.object_tokens)

        self.datas, self.data_lengths = self.read_pano_json()

    def read_pano_json(self):
        all_json_info, all_json_length = [], []
        for pano_json in self.pano_jsons:
            if pano_json.endswith(".json"):
                with open(pano_json, "r", encoding="utf-8") as f:
                    json_info = json.load(f)
            elif pano_json.endswith((".yaml", ".yml")):
                # Honey-style parquet plan: a YAML that lists parquet `data_file`
                # shards. Every shard is exposed lazily through _ParquetSource.
                with open(pano_json, "r", encoding="utf-8") as f:
                    plan = yaml.safe_load(f)
                shards = list(_iter_yaml_shards(plan))
                if not shards:
                    raise ValueError(f"No data files found in YAML: {pano_json}")
                suffixes = {os.path.splitext(path)[1].lower() for path, _cap in shards}
                if suffixes <= {".jsonl"}:
                    json_info = _JsonlCaptionSource(shards)
                elif suffixes <= {".parquet"}:
                    json_info = _ParquetSource(shards)
                else:
                    raise ValueError(f"YAML must contain only jsonl or only parquet files: {pano_json}")
            elif pano_json.endswith(".jsonl"):
                json_info = _JsonlCaptionSource([(pano_json, None)])
            elif pano_json.endswith(".parquet"):
                json_info = _ParquetSource([(pano_json, None)])
            else:
                json_info = load_from_disk(pano_json)
            all_json_info.append(json_info)
            all_json_length.append(len(json_info))
        return all_json_info, all_json_length

    def __len__(self):
        return sum(self.data_lengths) * self.repeats

    def prompt_aug(self, caption):
        random_number = random.random()
        if random_number < 0.6:
            prompt_index = random.randint(0, 29)
            prompt = PROMPT_LIST[prompt_index]
            if prompt_index < 15:
                prompt = prompt.replace("{prompt_suffix}", "in detail")
            return prompt
        if random_number > 0.8:
            word_count = len(caption.split())
            prompt = PROMPT_LIST[random.randint(0, 14)]
            if word_count < 10:
                return prompt.replace("{prompt_suffix}", f"in {word_count} words")
            if word_count > 200:
                return prompt.replace("{prompt_suffix}", "in more than 200 words")
            return prompt.replace("{prompt_suffix}", f"in about {round(word_count / 10) * 10} words")
        sentence_count = len([s for s in re.split(r"[.!?]", caption) if s.strip()])
        prompt = PROMPT_LIST[random.randint(0, 14)]
        return prompt.replace("{prompt_suffix}", "in a sentence" if sentence_count == 1 else f"in {sentence_count} sentences")

    @staticmethod
    def _find_dataset_index(index, data_lengths):
        cumulative = 0
        for i, length in enumerate(data_lengths):
            if index < cumulative + length:
                return i, index - cumulative
            cumulative += length
        raise IndexError(index)

    def _inject_whole_image_prompt(self, conversations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """For no-mask (whole-image caption) data, replace the first human turn
        with a randomly sampled instruction from WHOLE_IMAGE_PROMPT_LIST.

        COYO-Recaption rows carry an empty human turn (just ``<image>\\n``), so
        without this the model would train on a blank instruction. We keep any
        leading ``<image>`` marker so the template still inserts the image, and
        only rewrite the instruction text itself. Non-human turns (the gpt
        caption) are left untouched.
        """
        conversations = copy.deepcopy(conversations)
        prompt = _sample_whole_image_prompt()
        for conv in conversations:
            if conv.get("from") != "human":
                continue
            value = conv.get("value", "")
            explicit_prompt = value.replace("<image>\n", "").replace("<image>", "").strip()
            if explicit_prompt:
                break
            image_prefix = ""
            if "<image>" in value:
                # Preserve exactly one <image> marker (with its trailing newline
                # if present) so the chat template still gets the image slot.
                image_prefix = "<image>\n" if "<image>\n" in value else "<image>"
            conv["value"] = f"{image_prefix}{prompt}" if image_prefix else prompt
            break
        return conversations

    def _parse_annotations(self, ann_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        captions = [conv["value"] for conv in ann_info.get("conversations", []) if conv.get("from") == "gpt"]
        image = _load_image(ann_info.get("image"))
        if image is None or not captions:
            return None

        # Original human prompts from the json (mask-count-agnostic). Used when
        # there is no mask (0) or more than one mask (>=2): in both cases we
        # keep the json's own instruction text instead of prompt_aug / the
        # fixed "Describe the masked region" sentence.
        raw_human_prompts = [
            conv["value"].replace("<image>\n", "").replace("<image>", "").strip()
            for conv in ann_info.get("conversations", [])
            if conv.get("from") == "human"
        ]

        masks, mask_caption_data = _decode_masks(ann_info, image, len(captions))
        if not mask_caption_data:
            # No-mask data (whole-image caption). Behaviour is controlled by
            # QWEN35_GAR_NOMASK_FILL (see __init__):
            #   skip  -> plain Qwen path: NO visual_prompt_matrix at all, so the
            #            sample never feeds global_mask_values / mask_patch_embedding.
            #   all-1 -> fill whole image with <Prompt0>
            #   all-0 -> fill whole image with <NO_Prompt>
            conversations = self._inject_whole_image_prompt(ann_info["conversations"])
            if self.nomask_fill_skip:
                return {
                    "image": image,
                    "visual_prompt_matrix": None,
                    "conversations": conversations,
                    "bboxes": {},
                }
            fill_token = "<Prompt0>" if self.nomask_fill_all_one else "<NO_Prompt>"
            filled = self.visual_prompt_ids[fill_token] * np.ones((image.height, image.width), dtype=np.uint8)
            return {
                "image": image,
                "visual_prompt_matrix": Image.fromarray(filled),
                "conversations": conversations,
                "bboxes": {},
            }

        # If the json conversations already reference regions via <PromptN>
        # tokens (typically the multi-mask / grounded case), keep the original
        # conversations and only prepend the object list + a per-mask ROI block
        # that lists EVERY referenced region explicitly:
        #   <Prompt_i>: <Object_i> * roi_token_count
        # This mirrors GraspAnyRegion_Dataset._parse_annotations (the
        # `len(prompt_matches) > 0` branch), where each mask must be listed as
        # its own region ROI rather than being collapsed into a single turn.
        prompt_str = "\n".join(conv.get("value", "") for conv in ann_info.get("conversations", []))
        prompt_matches = sorted(
            set(re.findall(r"<Prompt(\d+)>", prompt_str)), key=lambda x: int(x)
        )
        if prompt_matches:
            return self._parse_with_explicit_prompts(image, ann_info, masks, prompt_matches)

        prompt_indexes = list(range(self.prompt_numbers))
        random.shuffle(prompt_indexes)
        num_selected = min(len(masks), len(captions), self.prompt_numbers)
        selected_indexes = prompt_indexes[:num_selected]

        # prompt_aug only applies to the single-mask case. For >=2 masks we use
        # the json's own human prompt for every turn (no aug, no fixed
        # sentence); if there aren't enough human turns, reuse the first one.
        multi_mask = num_selected >= 2

        def _instruction_for(turn_idx: int, caption: str) -> str:
            if multi_mask:
                if raw_human_prompts:
                    return raw_human_prompts[min(turn_idx, len(raw_human_prompts) - 1)]
                return "Describe this masked region in detail."
            if self.prompt_augmentation:
                return self.prompt_aug(caption)
            return "Describe this masked region in detail."

        conversation = []
        if num_selected > 0:
            object_list = [f"<Prompt{i}>" for i in selected_indexes]
            objects_desc = "There are some objects I am curious about: " + "; ".join(object_list) + "; "
            prompt = _instruction_for(0, captions[0])
            question = f"<Prompt{selected_indexes[0]}>: {('<Object' + str(selected_indexes[0]) + '>') * self.roi_token_count}{prompt}"
            conversation.append({"from": "human", "value": objects_desc + "\n" + question})
            conversation.append({"from": "gpt", "value": captions[0]})

        for idx in range(1, num_selected):
            prompt_idx = selected_indexes[idx]
            prompt = _instruction_for(idx, captions[idx])
            question = f"<Prompt{prompt_idx}>: {('<Object' + str(prompt_idx) + '>') * self.roi_token_count}{prompt}"
            conversation.append({"from": "human", "value": question})
            conversation.append({"from": "gpt", "value": captions[idx]})

        no_prompt_id = self.visual_prompt_ids["<NO_Prompt>"]
        filled = -1 * np.ones((image.height, image.width), dtype=np.int16)
        bboxes = {}
        for local_idx, prompt_idx in enumerate(selected_indexes):
            mask = masks[local_idx]
            if mask.shape[:2] != (image.height, image.width):
                mask = np.array(Image.fromarray(mask).resize(image.size, Image.NEAREST), dtype=np.uint8)
            prompt_id = self.visual_prompt_ids.get(f"<Prompt{prompt_idx}>", no_prompt_id)
            filled[(filled == -1) & mask.astype(bool)] = prompt_id
            coords = np.argwhere(mask)
            if coords.size == 0:
                continue
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            bboxes[str(self.object_token_ids[prompt_idx])] = (
                x_min / image.width,
                y_min / image.height,
                x_max / image.width,
                y_max / image.height,
            )
        filled[filled == -1] = no_prompt_id
        return {
            "image": image,
            "visual_prompt_matrix": Image.fromarray(filled.astype(np.uint8)),
            "conversations": conversation,
            "bboxes": bboxes,
        }

    def _parse_with_explicit_prompts(
        self,
        image: Image.Image,
        ann_info: Dict[str, Any],
        masks: List[np.ndarray],
        prompt_matches: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Handle samples whose conversations already reference regions via
        <PromptN> tokens (typically the multi-mask / grounded case).

        We keep the json's original conversations verbatim and only prepend an
        object list + a per-mask ROI block that lists EVERY referenced region
        explicitly (each mask listed as its own region ROI):

            There are some objects I am curious about: <Prompt_i>; ...
            <Prompt_i>: <Object_i> * roi_token_count
            ...

        This mirrors GraspAnyRegion_Dataset._parse_annotations (the
        `len(prompt_matches) > 0` branch).
        """
        no_prompt_id = self.visual_prompt_ids["<NO_Prompt>"]

        conversation = copy.deepcopy(ann_info["conversations"])

        objects_desc = "There are some objects I am curious about: "
        sub_image_desc = ""
        for digit in prompt_matches:
            prompt_idx = int(digit)
            if prompt_idx >= self.prompt_numbers or prompt_idx >= len(self.object_token_ids):
                # referenced prompt id is out of range for this model config
                continue
            prompt_token = f"<Prompt{prompt_idx}>"
            objects_desc += f"{prompt_token}; "
            object_tokens = ("<Object" + str(prompt_idx) + ">") * self.roi_token_count
            sub_image_desc += f"{prompt_token}: {object_tokens}\n"

        if not conversation:
            return None
        conversation[0]["value"] = (
            objects_desc + "\n" + sub_image_desc + "\n" + conversation[0]["value"]
        )

        filled = -1 * np.ones((image.height, image.width), dtype=np.int16)
        bboxes: Dict[str, Any] = {}
        for digit in prompt_matches:
            prompt_idx = int(digit)
            if prompt_idx >= self.prompt_numbers or prompt_idx >= len(masks):
                continue
            mask = masks[prompt_idx]
            if mask.shape[:2] != (image.height, image.width):
                mask = np.array(Image.fromarray(mask).resize(image.size, Image.NEAREST), dtype=np.uint8)
            prompt_id = self.visual_prompt_ids.get(f"<Prompt{prompt_idx}>", no_prompt_id)
            filled[(filled == -1) & mask.astype(bool)] = prompt_id
            coords = np.argwhere(mask)
            if coords.size == 0:
                continue
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            bboxes[str(self.object_token_ids[prompt_idx])] = (
                x_min / image.width,
                y_min / image.height,
                x_max / image.width,
                y_max / image.height,
            )
        filled[filled == -1] = no_prompt_id
        return {
            "image": image,
            "visual_prompt_matrix": Image.fromarray(filled.astype(np.uint8)),
            "conversations": conversation,
            "bboxes": bboxes,
        }

    def _image_content(self, image: Image.Image) -> Dict[str, Any]:
        content = {"type": "image", "image": image}
        if self.max_pixels > 0:
            content["max_pixels"] = self.max_pixels
        return content

    def _messages(self, image: Image.Image, conversations: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        messages = []
        for idx, conv in enumerate(conversations):
            role = "user" if conv["from"] == "human" else "assistant"
            text = conv["value"].replace("<image>\n", "")
            if idx == 0 and role == "user":
                messages.append({
                    "role": "user",
                    "content": [self._image_content(image), {"type": "text", "text": text}],
                })
            else:
                messages.append({"role": role, "content": [{"type": "text", "text": text}]})
        return messages

    def prepare_data(self, index):
        index = index % sum(self.data_lengths)
        data_idx, internal_index = self._find_dataset_index(index, self.data_lengths)
        ann_info = copy.deepcopy(self.datas[data_idx][internal_index])
        parsed = self._parse_annotations(ann_info)
        if parsed is None:
            return None

        image = parsed["image"]
        if image.width < 10 or image.height < 10:
            return None
        messages = self._messages(image, parsed["conversations"])

        inputs = qwen35_preprocess(messages, self.processor)

        # "skip" no-mask samples carry no visual_prompt_matrix: they take the
        # plain Qwen path with global_mask_values=None (no mask_patch_embedding).
        # For batches that MIX masked (region / all0 / all1) and skip samples we
        # still need a per-image mask stream so the model can add mask_embeds to
        # only the masked images. skip images therefore contribute an all-"NO
        # mask" (all-background) global_mask_values slab whose mask_embed is
        # dropped per-image via has_mask=False (see modeling forward), giving a
        # true plain-Qwen path for those images even inside a mixed batch.
        visual_prompt_matrix = parsed.get("visual_prompt_matrix")
        has_mask = visual_prompt_matrix is not None
        if not has_mask:
            # Build a background (<NO_Prompt>) mask slab so the per-image mask
            # stream stays aligned with pixel_values; its embed is zeroed out in
            # the model because has_mask=False for this image.
            image = parsed["image"]
            no_prompt_id = self.visual_prompt_ids["<NO_Prompt>"]
            filled = no_prompt_id * np.ones((image.height, image.width), dtype=np.uint8)
            visual_prompt_matrix = Image.fromarray(filled)
        mask_messages = self._messages(visual_prompt_matrix, parsed["conversations"])
        if os.environ.get("QWEN35_GAR_FAST_MASK_PREPROCESS", "0") == "1":
            mask_inputs = qwen35_preprocess_mask(mask_messages, self.processor_mask)
            if not torch.equal(inputs["image_grid_thw"], mask_inputs["image_grid_thw"]):
                raise ValueError("Image and mask patch grids must match")
        else:
            mask_inputs = qwen35_preprocess(mask_messages, self.processor_mask)
            if not torch.equal(inputs["input_ids"], mask_inputs["input_ids"]):
                return None
            if not torch.equal(inputs["attention_mask"], mask_inputs["attention_mask"]):
                return None
        global_mask_values = mask_inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")
        video_grid_thw = inputs.get("video_grid_thw")
        mm_token_type_ids = torch.zeros_like(inputs["input_ids"])
        image_token_id = getattr(self.processor.tokenizer, "image_token_id", None)
        video_token_id = getattr(self.processor.tokenizer, "video_token_id", None)
        if image_token_id is not None:
            mm_token_type_ids[inputs["input_ids"] == image_token_id] = 1
        if video_token_id is not None:
            mm_token_type_ids[inputs["input_ids"] == video_token_id] = 2

        position_ids, _ = get_rope_index_35(
            self.merge_size,
            inputs["input_ids"],
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=inputs["attention_mask"],
        )

        ret = {
            "input_ids": inputs["input_ids"].squeeze(0),
            "labels": inputs["labels"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "pixel_values": inputs.get("pixel_values"),
            "global_mask_values": global_mask_values,
            # Per-image flag: True -> add mask_patch_embedding for this image;
            # False -> plain Qwen path (skip no-mask sample). Lets a mixed batch
            # of region + skip samples share one forward. One entry per image in
            # this sample (skip samples always have exactly one image).
            "has_mask": [bool(has_mask)] * int(image_grid_thw.shape[0]) if image_grid_thw is not None else [],
            "image_grid_thw": image_grid_thw,
            "mm_token_type_ids": mm_token_type_ids.squeeze(0),
            "position_ids": position_ids,
            "bboxes": parsed["bboxes"],
        }

        # Optional debug: decode the full input_ids and the supervised part of
        # labels (labels == IGNORE_INDEX are masked out). Enable with
        #   export QWEN35_GAR_DEBUG=1
        if os.environ.get("QWEN35_GAR_DEBUG", "0") == "1":
            tok = self.processor.tokenizer
            input_ids_flat = ret["input_ids"].tolist()
            labels_flat = ret["labels"].tolist()
            label_ids = [tid for tid in labels_flat if tid != IGNORE_INDEX]
            print("=" * 60)
            print(f"[debug idx={index}] n_bboxes={len(ret['bboxes'])} "
                  f"seq_len={len(input_ids_flat)} n_label_tokens={len(label_ids)}")
            print("[debug input_ids.decode]\n" + tok.decode(input_ids_flat))
            print("[debug labels.decode]\n" + tok.decode(label_ids))
            print("=" * 60)
        return ret

    def _rand_another(self):
        return random.randint(0, max(sum(self.data_lengths) - 1, 0))

    def __getitem__(self, index):
        for _ in range(self._max_refetch + 1):
            try:
                data = self.prepare_data(index)
            except Exception:
                data = None
            if data is not None:
                return data
            index = self._rand_another()
        raise RuntimeError("Failed to fetch a valid Qwen3.5 GAR sample")


def build_dataset_from_env() -> Qwen35GARImageDataset:
    pano_jsons = os.environ.get("QWEN35_GAR_PANO_JSONS")
    if not pano_jsons:
        raise ValueError("Set QWEN35_GAR_PANO_JSONS to a comma-separated list of GAR json/dataset paths.")
    # <ObjectN> ROI placeholder special flag (always real added tokens).
    object_special = os.environ.get("QWEN35_GAR_ADD_SPECIAL_TOKENS", "0") == "1"
    # <PromptN>/<NO_Prompt> answer-text tokens. Separate switch so a
    # native-vocab teacher (prompts via native BPE) can be trained while the
    # <ObjectN> ROI tokens stay single-id. Defaults to the object switch.
    prompt_special_env = os.environ.get("QWEN35_GAR_PROMPT_SPECIAL_TOKENS")
    prompt_special = None if prompt_special_env is None else (prompt_special_env == "1")
    return Qwen35GARImageDataset(
        [path.strip() for path in pano_jsons.split(",") if path.strip()],
        model_path=os.environ.get("QWEN35_GAR_MODEL_PATH", DEFAULT_MODEL_PATH),
        repeats=int(os.environ.get("QWEN35_GAR_REPEATS", "1")),
        prompt_numbers=int(os.environ.get("QWEN35_GAR_PROMPT_NUMBERS", "5")),
        prompt_augmentation=os.environ.get("QWEN35_GAR_PROMPT_AUG", "0") == "1",
        add_special_tokens=object_special,
        prompt_special_tokens=prompt_special,
    )

