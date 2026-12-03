"""Offline GAR inference using the same plugin as serve.sh.

From the repository root, after `bash setup_env.sh '[all]'` and activating its environment:
  python inference/vllm/infer.py /path/to/gar-model --image image.jpg --mask-rle mask.json
  python inference/vllm/infer.py /path/to/gar-model --input items.jsonl --output answers.jsonl
  gar-infer /path/to/gar-model --input items.json --batch-size 64

Input is a JSON array or one JSON object per line:
  {"id": "example", "image": "image.jpg", "mask_rle": {"size": [H,W], "counts": "..."},
   "question": "Describe this masked region in detail."}
`mask_rle` may also be a list of COCO RLE masks; `masks` is an alias.
Relative image paths are resolved against the input file, not the working directory.
Omit masks for whole-image inference. Multiple masks are retained by default.
The model must already contain GAR config, weights, tokenizer and processor files.
This is an inference entry point; it does not implement benchmark timing.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="Converted GAR model directory or Hugging Face model ID")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="JSON array or JSONL requests")
    source.add_argument("--image", type=Path, help="Single image")
    parser.add_argument("--mask-rle", type=Path, help="Single-image mode: JSON COCO RLE or list of RLEs")
    parser.add_argument("--question", help="Override the question for every request")
    parser.add_argument("--output", type=Path, help="Write JSONL results; otherwise print each result")
    parser.add_argument("--limit", type=int, help="Use the first N requests")
    parser.add_argument("--batch-size", type=int, default=64, help="Requests per generate call, not fixed GPU batch size")
    parser.add_argument("--max-regions", type=int, help="Explicitly keep only the first N masks; default: all")
    parser.add_argument("--prompt-style", choices=("swift", "vma"), default="swift")
    parser.add_argument("--crop-mode", choices=("single", "auto", "full"), default="single")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args(argv)
    for key in ("limit", "batch_size", "max_regions", "max_tokens", "tensor_parallel_size",
                "max_model_len", "max_num_batched_tokens", "max_num_seqs"):
        value = getattr(args, key)
        if value is not None and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.mask_rle and not args.image:
        parser.error("--mask-rle requires --image; put each mask in the input JSON for batch mode")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if args.max_tokens >= args.max_model_len:
        parser.error("--max-model-len must leave room for input tokens beyond --max-tokens")
    if args.output and any(args.output.resolve() == p.resolve() for p in (args.input, args.image, args.mask_rle) if p):
        parser.error("--output must not overwrite an input file")
    return args


def load_items(args):
    if args.image:
        item = {"id": args.image.stem, "image": str(args.image.resolve())}
        if args.mask_rle:
            item["mask_rle"] = json.loads(args.mask_rle.read_text(encoding="utf-8"))
        items, base = [item], Path.cwd()
    else:
        text = args.input.read_text(encoding="utf-8")
        if text.lstrip().startswith("["):
            items = json.loads(text)
        else:
            items = [json.loads(line) for line in text.splitlines() if line.strip()]
        base = args.input.resolve().parent
    if not isinstance(items, list) or not items:
        raise ValueError("Input must contain at least one request")
    items = items[:args.limit]
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("image"), str):
            raise ValueError(f"Request {index} must be an object with an image path")
        image = Path(item["image"]).expanduser()
        if not image.is_absolute():
            image = base / image
        if not image.is_file():
            raise FileNotFoundError(f"Request {index}: {image}")
        if args.output and image.resolve() == args.output.resolve():
            raise ValueError(f"Output path would overwrite request {index}'s image")
        item["image"] = str(image.resolve())
        item.setdefault("id", index)
    return items


def configure_environment():
    # Model/plugin imports may initialize CUDA before the engine starts.
    # Spawn workers so they do not inherit an initialized CUDA context via fork.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # Propagated to spawned workers; respect other entries in an existing allowlist.
    plugins = [p.strip() for p in os.environ.get("VLLM_PLUGINS", "").split(",") if p.strip()]
    if plugins:
        os.environ["VLLM_PLUGINS"] = ",".join(dict.fromkeys([*plugins, "register_gar_qwen35"]))
    else:
        os.environ.pop("VLLM_PLUGINS", None)
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    kernels = [k.strip() for k in os.environ.get("VLLM_DISABLED_KERNELS", "").split(",") if k.strip()]
    os.environ["VLLM_DISABLED_KERNELS"] = ",".join(dict.fromkeys([*kernels, "deep_gemm"]))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main(argv=None):
    args = parse_args(argv)
    items = load_items(args)
    configure_environment()

    # Delay GPU and model imports so --help and input validation work without a GPU.
    from importlib import metadata
    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    import vllm_gar_qwen35
    from vllm_gar_qwen35.request_utils import build_offline_request, item_masks

    if not any(p.name == "register_gar_qwen35" for p in metadata.entry_points(group="vllm.general_plugins")):
        raise RuntimeError("Run the repository root setup_env.sh '[all]' before inference (workers need the plugin entry point)")
    vllm_gar_qwen35.register()
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if config.model_type != "GAR_Qwen35":
        raise ValueError("Expected a converted GAR_Qwen35 model; a raw Swift checkpoint is not loadable")
    region_limit = min(config.prompt_numbers, len(config.crop_token_ids))
    for item in items:
        if len(item_masks(item, args.max_regions)) > region_limit:
            raise ValueError(f"Request {item['id']} exceeds this model's {region_limit} region limit")

    llm = LLM(model=args.model, trust_remote_code=True, dtype="bfloat16",
              tensor_parallel_size=args.tensor_parallel_size,
              max_model_len=args.max_model_len,
              max_num_batched_tokens=args.max_num_batched_tokens,
              max_num_seqs=args.max_num_seqs,
              gpu_memory_utilization=args.gpu_memory_utilization,
              enforce_eager=args.enforce_eager,
              enable_prefix_caching=False,
              limit_mm_per_prompt={"image": 1}, seed=args.seed)
    sampling = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed)
    stream = sys.stdout
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        stream = args.output.open("w", encoding="utf-8")
    try:
        for start in range(0, len(items), args.batch_size):
            batch = items[start:start + args.batch_size]
            requests = []
            try:
                for item in batch:
                    request, _ = build_offline_request(
                        item, max_regions=args.max_regions, prompt_style=args.prompt_style,
                        crop_mode=args.crop_mode, tokens_per_crop=config.roi_output_size ** 2,
                        question=args.question)
                    requests.append(request)
                outputs = llm.generate(requests, sampling, use_tqdm=False)
                if len(outputs) != len(batch):
                    raise RuntimeError("vLLM returned an incomplete batch")
                for item, out in zip(batch, outputs):
                    completion = out.outputs[0]
                    if not completion.text.strip():
                        raise RuntimeError(f"Request {item['id']} returned an empty answer")
                    if completion.finish_reason not in ("stop", "length"):
                        raise RuntimeError(f"Request {item['id']} failed: {completion.finish_reason}")
                    result = dict(id=item["id"], image=item["image"], text=completion.text,
                                  prompt_tokens=len(out.prompt_token_ids),
                                  output_tokens=len(completion.token_ids),
                                  token_ids=list(completion.token_ids), finish_reason=completion.finish_reason)
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"Completed {start + len(batch)}/{len(items)}", file=sys.stderr)
            finally:
                for request in requests:
                    request["multi_modal_data"]["image"]["image"].close()
    finally:
        if args.output:
            stream.close()


if __name__ == "__main__":
    main()
