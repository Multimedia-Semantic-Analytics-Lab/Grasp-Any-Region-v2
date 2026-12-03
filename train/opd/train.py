"""Compile a portable MoPD config and launch verl with explicit run/resume state."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from train.opd.checkpoints import latest_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    from omegaconf import OmegaConf
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    counts = config["data"]["batch_counts"]
    resources = config["resources"]
    if len(counts) != 3 or any(not isinstance(n, int) or n <= 0 for n in counts):
        raise ValueError("batch_counts must contain positive caption/region/general counts")
    if resources["student_gpus"] <= 0 or sum(counts) % resources["student_gpus"]:
        raise ValueError("Global batch must be divisible by student_gpus")
    if resources["region_teacher_gpus"] != 1 or resources["general_teacher_gpus"] != 1:
        raise ValueError("This HF teacher profile supports one GPU per teacher")
    for name in ("steps", "topk", "chunk_size", "max_token_len_per_gpu"):
        if config["training"][name] <= 0:
            raise ValueError(f"training.{name} must be positive")
    if not 0 < config["rollout"]["gpu_memory_utilization"] < 1:
        raise ValueError("rollout.gpu_memory_utilization must be between 0 and 1")
    return config


def compile_config(config, run_dir, checkpoint_dir, resume=None):
    d, t, r, s, m = (config[key] for key in ("data", "training", "rollout", "resources", "models"))
    batch = sum(d["batch_counts"])
    context = d["max_prompt_length"] + d["max_response_length"] + 1
    overrides = {
        "algorithm.adv_estimator": "grpo", "algorithm.use_kl_in_reward": False,
        "algorithm.rollout_correction.bypass_mode": True,
        "algorithm.rollout_correction.rollout_is": None, "algorithm.rollout_correction.rollout_rs": None,
        "data.train_files": str(Path(d["train"]).expanduser().resolve()),
        "data.val_files": str(Path(d["validation"]).expanduser().resolve()),
        "data.train_batch_size": batch, "data.shuffle": False,
        "data.seed": config["runtime"]["seed"],
        "data.max_prompt_length": d["max_prompt_length"], "data.max_response_length": d["max_response_length"],
        "data.filter_overlong_prompts": False, "data.truncation": "error",
        "data.image_key": "images", "data.image_patch_size": 16,
        "data.mm_processor_kwargs.do_resize": False,
        "data.apply_chat_template_kwargs.enable_thinking": False,
        "data.custom_cls.path": str(Path(__file__).parent / "data/dataset.py"),
        "data.custom_cls.name": "Crop50MoPDDataset",
        "reward.custom_reward_function.path": str(Path(__file__).parent / "reward.py"),
        "reward.custom_reward_function.name": "compute_score",
        "actor_rollout_ref.model.path": m["student"], "actor_rollout_ref.model.trust_remote_code": True,
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.override_config.attn_implementation": "sdpa",
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.actor.strategy": "fsdp2",
        "actor_rollout_ref.actor.optim.lr": t["lr"], "actor_rollout_ref.actor.optim.weight_decay": 0.01,
        "actor_rollout_ref.actor.ppo_mini_batch_size": batch, "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.actor.use_dynamic_bsz": True,
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": t["max_token_len_per_gpu"],
        "actor_rollout_ref.actor.grad_clip": 1.0,
        "actor_rollout_ref.actor.loss_agg_mode": "seq-mean-token-mean",
        "actor_rollout_ref.actor.use_kl_loss": False, "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.calculate_entropy": False,
        "actor_rollout_ref.actor.freeze_vision_tower": True,
        "actor_rollout_ref.actor.use_torch_compile": True,
        "actor_rollout_ref.actor.fsdp_config.fsdp_size": s["student_gpus"],
        "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size": 1,
        "actor_rollout_ref.actor.fsdp_config.param_offload": t["param_offload"],
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": t["optimizer_offload"],
        "actor_rollout_ref.actor.fsdp_config.offload_policy": False,
        "actor_rollout_ref.actor.fsdp_config.reshard_after_forward": True,
        "actor_rollout_ref.actor.checkpoint.save_contents": ["model", "optimizer", "extra"],
        "actor_rollout_ref.ref.strategy": "fsdp2",
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.prompt_length": d["max_prompt_length"],
        "actor_rollout_ref.rollout.response_length": d["max_response_length"],
        "actor_rollout_ref.rollout.max_model_len": context,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.rollout.n": 1, "actor_rollout_ref.rollout.temperature": 1.0,
        "actor_rollout_ref.rollout.top_p": 1.0, "actor_rollout_ref.rollout.calculate_log_probs": True,
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz": True,
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu": t["max_token_len_per_gpu"],
        "actor_rollout_ref.rollout.enable_chunked_prefill": True,
        "actor_rollout_ref.rollout.cudagraph_capture_sizes": [1, 2, 4, 8],
        "trainer.logger": ["console"], "trainer.project_name": "gar_mopd",
        "trainer.experiment_name": config["experiment"], "trainer.n_gpus_per_node": s["student_gpus"],
        "trainer.nnodes": 1, "trainer.balance_batch": True, "trainer.critic_warmup": 0,
        "trainer.default_local_dir": str(checkpoint_dir), "trainer.val_before_train": False,
        "trainer.save_freq": t["save_freq"], "trainer.test_freq": -1,
        "trainer.total_epochs": 1, "trainer.total_training_steps": t["steps"],
        "trainer.resume_mode": "resume_path" if resume else "disable",
        "trainer.resume_from_path": str(resume) if resume else None,
        "trainer.v1.sampler.sync_refill_failed_groups": False,
        "distillation.enabled": True, "distillation.n_gpus_per_node": 2, "distillation.nnodes": 1,
        "distillation.teacher_key": "data_source",
        "distillation.distillation_loss.loss_mode": "forward_kl_topk",
        "distillation.distillation_loss.topk": t["topk"],
        "distillation.distillation_loss.use_policy_gradient": False,
        "distillation.distillation_loss.use_task_rewards": False,
        "distillation.distillation_loss.loss_max_clamp": 10.0,
        "distillation.distillation_loss.log_prob_min_clamp": -10.0,
        "distillation.distillation_loss.use_chunked_topk": True,
        "distillation.distillation_loss.chunked_topk_chunk_size": t["chunk_size"],
        "distillation.distillation_loss.compute_overlap_metrics": False,
    }
    for key, value in r.items():
        overrides[f"actor_rollout_ref.rollout.{key}"] = value
    for name, source, model in (("teacher1", "region", m["region_teacher"]), ("teacher2", "wholeimage", m["general_teacher"])):
        prefix = f"distillation.teacher_models.{name}"
        overrides.update({f"{prefix}.key": source, f"{prefix}.model_path": model,
                          f"{prefix}.num_replicas": 1, f"{prefix}.inference.name": "hf",
                          f"{prefix}.inference.tensor_model_parallel_size": 1,
                          f"{prefix}.inference.max_model_len": context,
                          f"{prefix}.inference.custom.trust_remote_code": True,
                          f"{prefix}.inference.custom.override_config.attn_implementation": "sdpa"})
    env = {
        "VERL_TEACHER_INDEPENDENT_PROMPT": "1", "VERL_TEACHER_PROCESSOR_PATH": m["region_teacher"],
        "VERL_GAR_DUAL_CHANNEL": "0", "VERL_TEACHER_BACKEND": "hf",
        "VERL_STUDENT_STRIP_EMPTY_THINK": str(int(config["runtime"]["strip_student_empty_think"])),
        "MOPD_REQUIRE_BALANCED_BATCH": "1", "MOPD_REGION_PER_BATCH": str(sum(d["batch_counts"][:2])),
        "VERL_LAUNCHER_NUM_GPUS": str(s["student_gpus"] + 2),
        "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0", "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false", "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "WANDB_MODE": "offline", "WANDB_DIR": str(run_dir / "wandb"),
    }
    if config["runtime"]["no_ray_runtime_env"]:
        env["VERL_DISABLE_RAY_RUNTIME_ENV"] = "1"
    return overrides, env


def hydra_args(overrides):
    # JSON quotes are Hydra grammar here, never interpolated into a shell command.
    return [f"++{key}={json.dumps(value, ensure_ascii=False)}" for key, value in overrides.items()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/mopd.yaml")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--verl-root", type=Path, default=os.environ.get("VERL_ROOT"))
    p.add_argument("--resume", choices=["latest"])
    p.add_argument("--resume-step", type=int)
    p.add_argument("--dry-run", action="store_true", help="Print effective config without touching GPUs or files")
    args = p.parse_args()
    config = load_config(args.config)
    run_dir = args.run_dir.resolve()
    checkpoint_dir = (args.checkpoint_dir or run_dir / "checkpoints").resolve()
    resume = None
    if args.resume or args.resume_step:
        resume = Path(latest_checkpoint(checkpoint_dir, args.resume_step)["path"])
        recorded = run_dir / "resolved_config.json"
        if recorded.is_file():
            previous = json.loads(recorded.read_text())
            for section in ("models", "data"):
                if previous[section] != config[section]:
                    raise ValueError(f"Resume must preserve the original {section} config")
            for key in ("steps", "topk"):
                if previous["training"][key] != config["training"][key]:
                    raise ValueError(f"Resume must preserve training.{key}")
    overrides, extra_env = compile_config(config, run_dir, checkpoint_dir, resume)
    command = [sys.executable, "-m", "train.opd.main_ppo"] + hydra_args(overrides)
    if args.dry_run:
        print(json.dumps({"config": config, "overrides": overrides, "env": extra_env, "command": command}, indent=2))
        return
    if args.verl_root is None:
        p.error("--verl-root or VERL_ROOT must point to the patched checkout")
    from train.opd.prepare_verl import verify
    from train.opd.preflight import preflight
    verl_root = args.verl_root.resolve()
    verify(verl_root)
    report = preflight(config, check_models=True)
    if resume is None and (list(checkpoint_dir.glob("global_step_*")) or (run_dir / "exit_code").exists()):
        raise ValueError("Existing run/checkpoints require explicit --resume latest or --resume-step")
    if resume and latest_checkpoint(checkpoint_dir, int(resume.name.removeprefix("global_step_")))["step"] >= config["training"]["steps"]:
        raise ValueError("Checkpoint has already reached the requested training target")
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "launch.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Check this process's visible devices; never stop other GPU processes.
        import torch
        required = config["resources"]["student_gpus"] + 2
        if torch.cuda.device_count() < required:
            raise ValueError(f"Need {required} visible GPUs; got {torch.cuda.device_count()}")
        # GPU UUIDs refer to this process's CUDA_VISIBLE_DEVICES mapping.
        uuids = {str(torch.cuda.get_device_properties(index).uuid) for index in range(required)}
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
        occupied = [line for line in apps.splitlines() if line.split(",")[0].strip() in uuids]
        if occupied:
            raise ValueError(f"Selected GPUs have running compute processes: {occupied}")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        history = run_dir / "attempts"
        history.mkdir(exist_ok=True)
        attempt = len(list(history.glob("*.json"))) + 1
        record = {"attempt": attempt, "started_at": time.time(), "resume": str(resume) if resume else None,
                  "config": config, "checkpoint_dir": str(checkpoint_dir), "preflight": report, "command": command}
        (history / f"{attempt:03}.json").write_text(json.dumps(record, indent=2) + "\n")
        for name in ("console.log", "exit_code", "launcher.pid"):
            old = run_dir / name
            if old.exists():
                old.rename(history / f"{attempt:03}_previous_{name}")
        (run_dir / "launcher.pid").write_text(str(os.getpid()) + "\n")
        (run_dir / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")
        env = os.environ | extra_env
        if not config["runtime"]["no_ray_runtime_env"]:
            env.pop("VERL_DISABLE_RAY_RUNTIME_ENV", None)
        env["PYTHONPATH"] = os.pathsep.join([str(verl_root), str(ROOT), env.get("PYTHONPATH", "")])
        code = 1
        child = None
        handlers = {}
        def forward_signal(signum, frame):
            if child and child.poll() is None:
                os.killpg(child.pid, signum)
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, forward_signal)
        try:
            with (run_dir / "console.log").open("w", buffering=1) as log:
                child = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1, start_new_session=True)
                for line in child.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log.write(line)
                code = child.wait()
        finally:
            if child and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
            (run_dir / "exit_code").write_text(str(code) + "\n")
            record.update(exit_code=code, finished_at=time.time())
            (history / f"{attempt:03}.json").write_text(json.dumps(record, indent=2) + "\n")
        raise SystemExit(code)


if __name__ == "__main__":
    main()
