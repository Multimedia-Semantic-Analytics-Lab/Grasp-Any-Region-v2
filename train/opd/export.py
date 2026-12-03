"""Export a complete native-Qwen FSDP checkpoint to HF using CPU only.

Validate all rank tensors, HF loading, a multimodal forward, and file checksums
before atomically publishing a new destination directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from train.opd.checkpoints import latest_checkpoint


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_checkpoint(root, output, step=None, base_model=None, untied_weights=False):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import gc
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from verl.model_merger.base_model_merger import ModelMergerConfig
    from verl.model_merger.fsdp_model_merger import FSDPModelMerger

    info = latest_checkpoint(root, step)
    source = Path(info["path"]) / "actor"
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    # safetensors serialization requires mmap support, which HDFS mounts may lack.
    # Generate locally, then checksum a destination-side upload before publication.
    staging = Path(tempfile.mkdtemp(prefix=f"{output.name}.export-", dir="/tmp"))
    upload = None
    try:
        with tempfile.TemporaryDirectory(prefix="gar-opd-export-shards-", dir="/tmp") as cache:
            local = Path(cache)
            shutil.copytree(source / "huggingface", local / "huggingface")
            shutil.copyfile(source / "fsdp_config.json", local / "fsdp_config.json")
            for rank in range(info["world_size"]):
                name = f"model_world_size_{info['world_size']}_rank_{rank}.pt"
                shutil.copyfile(source / name, local / name)
                if (source / name).stat().st_size != (local / name).stat().st_size:
                    raise ValueError(f"Incomplete local copy: {name}")
            if untied_weights:
                config_path = local / "huggingface/config.json"
                config = json.loads(config_path.read_text())
                config["tie_word_embeddings"] = False
                if "text_config" in config:
                    config["text_config"]["tie_word_embeddings"] = False
                config_path.write_text(json.dumps(config, indent=2) + "\n")
            merger = FSDPModelMerger(ModelMergerConfig(
                operation="merge", backend="fsdp", local_dir=str(local), target_dir=str(staging),
                hf_model_config_path=str(local / "huggingface"),
            ))
            merger.merge_and_save()
            merger.cleanup()
            model, loading = AutoModelForImageTextToText.from_pretrained(
                staging, local_files_only=True, dtype=torch.bfloat16,
                attn_implementation="sdpa", output_loading_info=True,
            )
            if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise ValueError(f"HF loading mismatch: {loading}")
            model.eval()
            current = model.state_dict()
            for rank in range(info["world_size"]):
                saved = torch.load(local / f"model_world_size_{info['world_size']}_rank_{rank}.pt", map_location="cpu", weights_only=False)
                if set(saved) != set(current):
                    raise ValueError("HF/checkpoint tensor key sets differ")
                for key, value in saved.items():
                    shard = value.to_local() if hasattr(value, "to_local") else value
                    expected = current[key]
                    if hasattr(value, "placements"):
                        mesh = value.device_mesh.mesh
                        coordinates = (mesh == rank).nonzero().reshape(-1).tolist()
                        if len(coordinates) != mesh.ndim:
                            raise ValueError(f"Cannot locate rank {rank} for {key}")
                        for axis, placement in enumerate(value.placements):
                            if placement.is_shard():
                                chunks = torch.chunk(expected, mesh.shape[axis], dim=placement.dim)
                                index = coordinates[axis]
                                expected = chunks[index] if index < len(chunks) else expected.narrow(placement.dim, 0, 0)
                            elif not placement.is_replicate():
                                raise ValueError(f"Unsupported placement: {placement}")
                    if shard.shape != expected.shape or not torch.isfinite(shard).all() or not torch.equal(shard.bfloat16(), expected):
                        raise ValueError(f"Tensor mismatch rank={rank} key={key}")
                tensor_count = len(saved)
                del saved
                print(f"RANK_VERIFIED {rank}", flush=True)
            del current
        gc.collect()
        processor = AutoProcessor.from_pretrained(staging, local_files_only=True)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = processor(text=[prompt], images=[Image.new("RGB", (64, 64), "red")], return_tensors="pt")
        with torch.inference_mode():
            result = model(**inputs, use_cache=False, logits_to_keep=1)
        if not torch.isfinite(result.logits).all():
            raise ValueError("Non-finite multimodal forward")
        report = info | {"all_ranks_verified": True, "tensor_count": tensor_count,
                         "export_dtype": "bfloat16", "untied_weights": untied_weights,
                         "multimodal_logits_shape": list(result.logits.shape), "status": "PASS"}
        (staging / "export_verification.json").write_text(json.dumps(report, indent=2) + "\n")
        if base_model and (Path(base_model) / "LICENSE").is_file():
            shutil.copyfile(Path(base_model) / "LICENSE", staging / "LICENSE")
        del model, processor, inputs, result
        gc.collect()
        files = sorted(p for p in staging.rglob("*") if p.is_file())
        hashes = {str(p.relative_to(staging)): sha256(p) for p in files}
        (staging / "SHA256SUMS").write_text("".join(f"{checksum}  {name}\n" for name, checksum in hashes.items()))
        for name, checksum in hashes.items():
            if sha256(staging / name) != checksum:
                raise ValueError(f"Checksum changed before publication: {name}")
        upload = Path(tempfile.mkdtemp(prefix=f".{output.name}.upload-", dir=output.parent))
        for name, checksum in hashes.items():
            destination = upload / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(staging / name, destination)
            if destination.stat().st_size != (staging / name).stat().st_size or sha256(destination) != checksum:
                raise ValueError(f"Destination checksum mismatch: {name}")
            print(f"COPY_VERIFIED {name}", flush=True)
        shutil.copyfile(staging / "SHA256SUMS", upload / "SHA256SUMS")
        if sha256(upload / "SHA256SUMS") != sha256(staging / "SHA256SUMS"):
            raise ValueError("Destination checksum manifest mismatch")
        (upload / "_SUCCESS").write_text("All rank tensors, HF loading, multimodal forward, and destination SHA256 verified\n")
        # The upload is on the destination filesystem, permitting atomic rename.
        if output.exists():
            raise FileExistsError(output)
        upload.rename(output)
        print(json.dumps(report | {"output": str(output)}, indent=2), flush=True)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        if upload is not None and upload.exists():
            shutil.rmtree(upload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--step", type=int, help="Defaults to the latest complete checkpoint")
    p.add_argument("--base-model", type=Path, help="Optional source model LICENSE")
    p.add_argument("--untied-weights", action="store_true", help="Use only when original embedding/lm_head are independent")
    args = p.parse_args()
    export_checkpoint(args.checkpoint_root, args.output, args.step, args.base_model, args.untied_weights)


if __name__ == "__main__":
    main()
