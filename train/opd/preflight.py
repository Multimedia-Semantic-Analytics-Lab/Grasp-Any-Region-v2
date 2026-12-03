"""Check data ratios, image paths, teacher ROI IDs, and shared token semantics."""
import argparse
from collections import Counter
import json

from train.opd.data.crop import sample_student_row
from train.opd.data.schema import decoded, pool, validate_row


def validate_batches(rows, counts):
    batch = sum(counts)
    if not rows or len(rows) % batch:
        raise ValueError("Training parquet must contain complete global batches")
    expected = dict(zip(("caption", "region", "general"), counts, strict=True))
    for start in range(0, len(rows), batch):
        actual = dict(Counter(pool(row) for row in rows[start:start + batch]))
        if actual != expected:
            raise ValueError(f"Batch {start // batch}: expected {expected}, got {actual}")


def validate_tokenizers(models):
    from transformers import AutoConfig, AutoTokenizer
    tokenizers = {name: AutoTokenizer.from_pretrained(path, trust_remote_code=True) for name, path in models.items()}
    student = tokenizers["student"]
    vocab = student.get_vocab()
    configs = {name: AutoConfig.from_pretrained(path, trust_remote_code=True) for name, path in models.items()}
    student_size = getattr(configs["student"], "text_config", configs["student"]).vocab_size
    for name in ("region_teacher", "general_teacher"):
        teacher = tokenizers[name]
        teacher_vocab = teacher.get_vocab()
        # Teacher-only ROI tokens are allowed within the student's padded embedding vocabulary.
        shared = vocab.keys() & teacher_vocab.keys()
        if len(shared) < len(vocab) or any(vocab[token] != teacher_vocab[token] for token in shared):
            raise ValueError(f"{name}: response token IDs have different semantics")
        teacher_size = getattr(configs[name], "text_config", configs[name]).vocab_size
        if teacher_size > student_size:
            raise ValueError(f"{name}: teacher top-k may contain IDs outside student logits")
        for attr in ("eos_token_id", "pad_token_id"):
            if getattr(student, attr) != getattr(teacher, attr):
                raise ValueError(f"{name}: incompatible {attr}")
    return tokenizers, student_size


def check_student_lengths(config, rows, samples):
    """Check both crop branches on CPU. -1 checks all rows; positive values sample."""
    import re
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info
    processor = AutoProcessor.from_pretrained(config["models"]["student"], trust_remote_code=True)
    rows = rows if samples < 0 else rows[:samples]
    maximum = 0
    budget = min(config["data"]["max_prompt_length"],
                 config["training"]["max_token_len_per_gpu"] - config["data"]["max_response_length"] - 1)
    for row in rows:
        for crop in (False, True):
            sampled = sample_student_row(row, crop)
            images = iter(sampled["images"])
            messages = []
            for message in sampled["prompt"]:
                content = []
                for part in re.split("(<image>)", message["content"]):
                    if part == "<image>":
                        content.append({"type": "image", **next(images)})
                    elif part:
                        content.append({"type": "text", "text": part})
                messages.append({"role": message["role"], "content": content})
            pictures, _ = process_vision_info(messages, image_patch_size=16)
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if config["runtime"]["strip_student_empty_think"]:
                suffix = "<think>\n\n</think>\n\n"
                if not prompt.endswith(suffix):
                    raise ValueError("Student prefix does not have the expected empty think suffix")
                prompt = prompt[:-len(suffix)]
            inputs = processor(text=[prompt], images=pictures, do_resize=False, return_tensors="pt")
            length = inputs.input_ids.shape[-1]
            maximum = max(maximum, length)
            if length > budget:
                raise ValueError(f"Student prefix length {length} exceeds reserved packing/prompt budget {budget}")
    return {"rows": len(rows), "both_crop_branches": True, "max_student_prefix": maximum, "prefix_budget": budget}


def preflight(config, check_models=True, length_check_samples=0):
    import pyarrow.parquet as pq
    rows = pq.read_table(config["data"]["train"]).to_pylist()
    counts = config["data"]["batch_counts"]
    validate_batches(rows, counts)
    if len(rows) != sum(counts) * config["training"]["steps"]:
        raise ValueError("Target steps must cover the prepared data exactly once")
    validation = pq.read_table(config["data"]["validation"]).to_pylist()
    validate_batches(validation, counts)
    paths = set()
    for row in rows + validation:
        paths.update(validate_row(row, check_paths=False))
        for crop in (False, True):
            sample_student_row(row, crop)
    from pathlib import Path
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} image/crop paths: {missing[:10]}")
    if check_models:
        tokenizers, size = validate_tokenizers(config["models"])
        if config["training"]["topk"] > size:
            raise ValueError("topk exceeds student vocabulary")
        teacher = tokenizers["region_teacher"]
        for row in rows + validation:
            if row["data_source"] == "region":
                messages = decoded(row["teacher_prompt"], [])
                prefix = teacher.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                absent = [key for key in decoded(row["bboxes"], {}) if int(key) not in prefix]
                if absent:
                    raise ValueError(f"Teacher ROI token IDs absent from its prefix: {absent}")
    lengths = check_student_lengths(config, rows, length_check_samples) if length_check_samples else None
    return {"rows": len(rows), "steps": len(rows) // sum(counts),
            "pools": dict(Counter(pool(r) for r in rows)), "image_paths_checked": len(paths),
            "both_crop_branches_checked": True, "tokenizers_checked": check_models, "student_length_checks": lengths}


def main():
    from train.opd.train import load_config
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/mopd.yaml")
    p.add_argument("--data-only", action="store_true")
    p.add_argument("--length-check-samples", type=int, default=0, help="CPU student length checks: 0 skips, -1 all, N first N rows")
    args = p.parse_args()
    print(json.dumps(preflight(load_config(args.config), not args.data_only, args.length_check_samples), indent=2))


if __name__ == "__main__":
    main()
