#!/usr/bin/env python3
"""Score region-bench predictions from gar_infer_bench.py / qwen_base_region_bench.py.

  ferret  Ferret-Bench refer_desc. Text-only GPT review against the GPT-4
          reference answer (Ferret rule.json + context.jsonl), as in
          ml-ferret / GAR. Score = mean(pred) / mean(ref) * 100.
  mdvp    MDVP-Bench detailed caption (the 364 single-region rows of
          mdvp_caption_mask.json). GPT review WITH the image, the region box
          painted on it (MDVP rule.json "box"), against the GT caption.
          Score = mean(pred) / mean(gt) * 100 per domain, plus macro / micro.
  lvis    Osprey referring object classification: Semantic Similarity
  paco    (all-MiniLM-L6-v2 cosine) and Semantic IoU against the class name,
          with Osprey's lvis_paco_eval.py post-processing. Reported on the raw
          output and on a category phrase extracted from it by a text-only LLM.

Both prediction formats are accepted (``key`` from gar_infer_bench.py,
``_bench_key`` from qwen_base_region_bench.py). Output defaults to
``<pred_dir>/<bench>_eval.json``; GPT reviews are cached per key so reruns resume.
"""
from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import re
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_ENDPOINT,
    GPT4O_MODEL,
    load_json,
    save_json,
)

EVAL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = EVAL_ROOT.parent / "data" / "benchmarks"
DEFAULT_BERT = EVAL_ROOT / "_vendor" / "all-MiniLM-L6-v2"
SYSTEM_PROMPT = "You are a helpful and precise assistant for checking the quality of the answer."

MDVP_CONTEXT = (
    ("natural", "The image is a natural image."),
    ("ocr", "The image contains text, and the user wishes to know the content of the text."),
    ("screen", "The image is a screenshot from a mobile phone or webpage."),
    ("panel", "The image is a multi-panel figure."),
    ("android", "The image is an andriod screenshot."),
    ("web", "The image is a webpage screenshot."),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", required=True, choices=("ferret", "mdvp", "lvis", "paco"))
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                        help="Benchmark annotations, references, rules and images")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--judge-model", default=GPT4O_MODEL,
                        help="Gateway model name. NOTE: the gateway currently serves "
                             "'gpt-4o-2024-11-20' with gpt-5-mini; the served model is recorded.")
    parser.add_argument("--max-tokens", type=int, default=4096,
                        help="Reasoning judges spend tokens before answering; keep this large.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--base-url", default=None, help="Optional local text-only OpenAI judge endpoint.")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--bert", type=Path, default=DEFAULT_BERT)
    parser.add_argument("--extract-model", default="gpt-4o-2024-08-06",
                        help="lvis/paco: text-only LLM that names the described object "
                             "(gateway serves this name with gpt-4.1-mini).")
    parser.add_argument("--no-extract", action="store_true",
                        help="lvis/paco: score the raw outputs only (Osprey protocol as-is).")
    args = parser.parse_args()
    if args.base_url and args.bench == "mdvp":
        parser.error("MDVP requires the multimodal judge; do not use a text-only endpoint")
    return args


def record_key(rec: Dict[str, Any], idx: int) -> str:
    for name in ("key", "_bench_key"):
        if rec.get(name) is not None:
            return str(rec[name])
    return str(idx)


def load_predictions(path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit(f"{path}: expected a list of records")
    return [(record_key(rec, i), rec) for i, rec in enumerate(data)]


def prediction_text(rec: Dict[str, Any]) -> str:
    text = rec.get("model_output")
    if text is None:
        text = rec.get("caption", "")
    return str(text).strip()


# ---------------------------------------------------------------------------
# GPT review (Ferret / MDVP)
# ---------------------------------------------------------------------------
class Reviewer:
    def __init__(self, model: str, max_tokens: int, base_url=None, api_key="EMPTY"):
        import openai

        self.client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=120, max_retries=0) if base_url else openai.AzureOpenAI(
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_version=AZURE_OPENAI_API_VERSION,
            api_key=AZURE_OPENAI_API_KEY,
        )
        self.model = model
        self.max_tokens = max_tokens
        self.local = bool(base_url)

    def __call__(self, content: Any, retries: int = 16) -> Tuple[str, Optional[str]]:
        import random
        import time

        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ],
                    max_tokens=self.max_tokens,
                    extra_headers={"X-TT-LOGID": uuid.uuid4().hex},
                )
                text = resp.choices[0].message.content or ""
                if self.local and resp.model != self.model:
                    raise ValueError(f"Judge identity mismatch: {resp.model}")
                if text.strip():
                    return text, resp.model
                last_exc = RuntimeError(f"empty response (finish_reason={resp.choices[0].finish_reason})")
            except Exception as exc:
                last_exc = exc
            # gateway qpm limit (429) resets per minute
            time.sleep(min(2 ** attempt, 60) + random.uniform(0, 5))
        print(f"[warn] review failed after {retries} tries: {last_exc}")
        return "", None


def parse_score_pair(review: str) -> List[float]:
    """Rule asks for 'score1 score2' on the first line; fall back to the first
    two numbers anywhere in the review."""
    lines = [ln for ln in review.splitlines() if ln.strip()]
    for text in ([lines[0]] if lines else []) + [review]:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", " "))
        if len(nums) >= 2:
            return [float(nums[0]), float(nums[1])]
    return [-1.0, -1.0]


def run_reviews(
    jobs: List[Tuple[str, Dict[str, Any], Any]],
    cache_path: Path,
    reviewer: Reviewer,
    workers: int,
) -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = load_json(cache_path, {})
    pending = [job for job in jobs if job[0] not in cache or cache[job[0]].get("tuple", [-1])[0] < 0]
    lock = threading.Lock()

    def work(job):
        key, meta, content = job
        review, served = reviewer(content)
        entry = dict(meta)
        entry.update({"content": review, "tuple": parse_score_pair(review), "judge_served_model": served})
        with lock:
            cache[key] = entry
            if len(cache) % 20 == 0:
                save_json(cache_path, cache)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(tqdm(pool.map(work, pending), total=len(pending), desc="review"))
    save_json(cache_path, cache)
    return cache


def ratio_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [r["tuple"] for r in rows if r["tuple"][0] > 0 and r["tuple"][1] >= 0]
    if not valid:
        return {"score": 0.0, "n": 0, "n_invalid": len(rows)}
    arr = np.asarray(valid, dtype=float)
    ref, pred = arr.mean(0).tolist()
    return {
        "score": round(pred / ref * 100, 2),
        "ref_mean": round(ref, 3),
        "pred_mean": round(pred, 3),
        "n": len(valid),
        "n_invalid": len(rows) - len(valid),
    }


def served_models(cache: Dict[str, Dict[str, Any]]) -> List[str]:
    return sorted({str(v.get("judge_served_model")) for v in cache.values()})


def ferret_postprocess(answer: str) -> str:
    for match in re.findall(r"\[.*?\]", answer):
        answer = answer.replace(" " + match, "")
    return answer


def judge_ferret(args, preds, out_path: Path) -> Dict[str, Any]:
    gpt_dir = args.data_root / "Ferret-Bench" / "ferret_gpt4_data"
    read_jsonl = lambda p: [json.loads(x) for x in p.read_text().splitlines() if x.strip()]  # noqa: E731
    questions = {str(q["question_id"]): q for q in read_jsonl(gpt_dir / "refer_desc" / "question.jsonl")}
    answers = {str(a["question_id"]): a for a in read_jsonl(gpt_dir / "refer_desc" / "answer.jsonl")}
    contexts = {c["image"]: c for c in read_jsonl(gpt_dir / "refer_desc" / "context.jsonl")}
    rule = json.loads((gpt_dir / "rule.json").read_text())["refer_desc"]

    jobs = []
    for key, rec in preds:
        ques = questions[key]
        pred = ferret_postprocess(prediction_text(rec))
        content = (
            f"[Context]\n{contexts[ques['image']]['text']}\n\n"
            f"[Question]\n{ques['text']}\n\n"
            f"[{rule['role']} 1]\n{answers[key]['text']}\n\n[End of {rule['role']} 1]\n\n"
            f"[{rule['role']} 2]\n{pred}\n\n[End of {rule['role']} 2]\n\n"
            f"[System]\n{rule['prompt']}\n\n"
        )
        jobs.append((key, {"question_id": key, "category": "refer_desc", "answer2": pred}, content))

    cache = run_reviews(jobs, out_path.with_name(out_path.stem + "_reviews.json"),
                        Reviewer(args.judge_model, args.max_tokens, args.base_url, args.api_key), args.workers)
    rows = [cache[key] for key, _ in preds]
    return {"refer_desc": ratio_summary(rows), "judge_served_model": served_models(cache)}


def resolve_mdvp_image(path_str: str, mdvp_root: Path) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    parts = p.parts
    if "data" in parts:
        local = mdvp_root / "data" / Path(*parts[parts.index("data") + 1:])
        if local.exists():
            return local
    raise FileNotFoundError(path_str)


def mdvp_context(dataset_name: str) -> str:
    for needle, text in MDVP_CONTEXT:
        if needle in dataset_name:
            return text
    return ""


def painted_box_jpeg(image_path: Path, rle: Dict[str, Any]) -> str:
    """Same look as MDVP paint_util.paint_text_box: darken 0.8 + green box + index."""
    from pycocotools import mask as mask_utils

    x, y, w, h = [int(round(v)) for v in mask_utils.toBbox(rle).tolist()]
    image = Image.open(image_path).convert("RGB")
    image = Image.blend(Image.new("RGB", image.size), image, 0.8)
    draw = ImageDraw.Draw(image)
    draw.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=2)
    tx, ty = x + 5, max(0, y - 18)
    draw.rectangle([tx, ty, tx + 12, ty + 16], fill=(0, 0, 0))
    draw.text((tx + 2, ty + 2), "1", fill=(255, 255, 255))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def judge_mdvp(args, preds, out_path: Path) -> Dict[str, Any]:
    mdvp_root = args.data_root / "MDVP-Bench"
    gt_rows = json.loads((mdvp_root / "annotations" / "mdvp_caption_mask.json").read_text())
    rule = json.loads((mdvp_root / "annotations" / "rule.json").read_text())["box"]

    jobs = []
    for key, rec in preds:
        gt = gt_rows[int(key)]
        rle = gt["mask_rle"]
        if isinstance(rle, str):
            rle = ast.literal_eval(rle)
        image_b64 = painted_box_jpeg(resolve_mdvp_image(gt["image_path"], mdvp_root), rle)
        pred = prediction_text(rec)
        text = (
            f"[Context]\n{mdvp_context(gt['dataset_name'])}\n\n"
            f"[Question]\n{gt['question']}\n\n"
            f"[{rule['role']} 1]\n{gt['caption']}\n\n[End of {rule['role']} 1]\n\n"
            f"[{rule['role']} 2]\n{pred}\n\n[End of {rule['role']} 2]\n\n"
            f"[System]\n{rule['prompt']}\n\n"
        )
        content = [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}", "detail": "high"}},
        ]
        jobs.append((key, {"question_id": key, "category": gt["dataset_name"], "answer2": pred}, content))

    cache = run_reviews(jobs, out_path.with_name(out_path.stem + "_reviews.json"),
                        Reviewer(args.judge_model, args.max_tokens), args.workers)
    rows = [cache[key] for key, _ in preds]
    summary: Dict[str, Any] = {}
    for category in sorted({r["category"] for r in rows}):
        summary[category] = ratio_summary([r for r in rows if r["category"] == category])
    domain_scores = [v["score"] for v in summary.values() if v["n"]]
    summary["macro_avg"] = round(float(np.mean(domain_scores)), 2) if domain_scores else 0.0
    summary["micro_all"] = ratio_summary(rows)
    summary["judge_served_model"] = served_models(cache)
    return summary


# ---------------------------------------------------------------------------
# LVIS / PACO (Osprey lvis_paco_eval.py)
# ---------------------------------------------------------------------------
def osprey_clean_output(text: str) -> str:
    text = text.strip()
    if ":" in text:
        text = text.split(":")[1]
    for ch in (".", ":", ","):
        text = text.replace(ch, " ")
    return text


def semantic_iou(value: str, target: str) -> float:
    a, b = set(value.split()), set(target.split())
    return len(a & b) / len(a | b) if (a | b) else 0.0


class SentenceEncoder:
    """all-MiniLM-L6-v2 as sentence-transformers runs it: mean pooling + L2 norm."""

    def __init__(self, path: Path):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModel.from_pretrained(str(path)).to(self.device).eval()

    def encode(self, texts: List[str], batch_size: int = 256) -> np.ndarray:
        torch = self.torch
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                   max_length=256, return_tensors="pt").to(self.device)
            with torch.no_grad():
                hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(emb, dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)


EXTRACT_PROMPT = """The following text describes one object, or one part of an object, in an image.
Name the thing being described with a short noun phrase of at most 4 words, e.g. "dog", "baseball glove", "traffic light".
If the text describes a part of an object, answer as "<object> <part>", e.g. "mug handle", "car wheel".
Output only the noun phrase, without punctuation or explanation.

Text:
{text}"""


def extract_categories(args, preds, cache_path: Path) -> Dict[str, str]:
    """Region-caption models answer with full descriptions even when asked for a
    single word, so a text-only LLM (never shown the GT class) names the object."""
    cache: Dict[str, Dict[str, Any]] = load_json(cache_path, {})
    reviewer = Reviewer(args.extract_model, args.max_tokens, args.base_url, args.api_key)
    pending = [(key, rec) for key, rec in preds if not cache.get(key, {}).get("phrase")]
    lock = threading.Lock()

    def work(job):
        key, rec = job
        text = prediction_text(rec)
        phrase, served = reviewer(EXTRACT_PROMPT.format(text=text)) if text else ("", None)
        phrase = phrase.strip().splitlines()[0].strip().strip('"').strip(".") if phrase.strip() else ""
        with lock:
            cache[key] = {"phrase": phrase, "served_model": served}
            if len(cache) % 200 == 0:
                save_json(cache_path, cache)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(tqdm(pool.map(work, pending), total=len(pending), desc="extract"))
    save_json(cache_path, cache)
    return {key: cache[key]["phrase"] for key, _ in preds}


def class_scores(encoder: SentenceEncoder, outputs: List[str], categories: List[str]) -> Tuple[np.ndarray, List[float]]:
    sims = (encoder.encode(outputs) * encoder.encode(categories)).sum(-1)
    ious = [semantic_iou(o.lower(), c.lower()) for o, c in zip(outputs, categories)]
    return sims, ious


def judge_class(args, preds, out_path: Path) -> Dict[str, Any]:
    raw = [osprey_clean_output(prediction_text(rec)) for _, rec in preds]
    categories = [str(rec.get("category_name") or "").replace("_", " ").replace(":", " ") for _, rec in preds]
    encoder = SentenceEncoder(args.bert)
    raw_sims, raw_ious = class_scores(encoder, raw, categories)
    n_words = [len(o.split()) for o in raw]
    summary: Dict[str, Any] = {
        "raw": {
            "semantic_similarity": round(float(np.mean(raw_sims)) * 100, 2),
            "semantic_iou": round(float(np.mean(raw_ious)) * 100, 2),
            "avg_pred_words": round(float(np.mean(n_words)), 2),
            "frac_pred_over_5_words": round(float(np.mean([n > 5 for n in n_words])), 4),
        },
        "n": len(preds),
    }
    records = [
        {"key": key, "category": cat, "raw_pred": out, "raw_ss": round(float(s), 4), "raw_siou": round(i, 4)}
        for (key, _), cat, out, s, i in zip(preds, categories, raw, raw_sims, raw_ious)
    ]

    if not args.no_extract:
        cache_path = out_path.with_name(out_path.stem + "_extract.json")
        phrases = extract_categories(args, preds, cache_path)
        extracted = [osprey_clean_output(phrases[key]) for key, _ in preds]
        sims, ious = class_scores(encoder, extracted, categories)
        summary["extracted"] = {
            "semantic_similarity": round(float(np.mean(sims)) * 100, 2),
            "semantic_iou": round(float(np.mean(ious)) * 100, 2),
            "extract_model": args.extract_model,
            "extract_served_model": sorted({str(v.get("served_model")) for v in load_json(cache_path, {}).values()}),
            "n_empty": sum(1 for x in extracted if not x.strip()),
        }
        for rec, phrase, s, i in zip(records, extracted, sims, ious):
            rec.update({"pred": phrase, "ss": round(float(s), 4), "siou": round(i, 4)})

    save_json(out_path.with_name(out_path.stem + "_records.json"), records)
    return summary


def main() -> int:
    args = parse_args()
    preds = load_predictions(args.pred)
    errors = sum(1 for _, rec in preds if prediction_text(rec).startswith("Error:"))
    out_path = args.output or args.pred.with_name(f"{args.bench}_eval.json")
    print(f"Bench  : {args.bench}\nPred   : {args.pred} ({len(preds)} records, {errors} inference errors)\nOutput : {out_path}")

    if args.bench == "ferret":
        summary = judge_ferret(args, preds, out_path)
    elif args.bench == "mdvp":
        summary = judge_mdvp(args, preds, out_path)
    else:
        summary = judge_class(args, preds, out_path)
    summary["pred"] = str(args.pred)
    summary["n_records"] = len(preds)
    summary["n_inference_errors"] = errors
    save_json(out_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
