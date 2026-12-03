"""Select completed FSDP checkpoints; ignore in-progress or missing shards."""
import json
from pathlib import Path


def inspect_checkpoint(root, step):
    directory = Path(root) / f"global_step_{step}"
    actor = directory / "actor"
    config = actor / "fsdp_config.json"
    if not config.is_file():
        raise ValueError(f"Missing FSDP metadata: {config}")
    size = int(json.loads(config.read_text())["world_size"])
    if size < 1:
        raise ValueError("Invalid checkpoint world_size")
    files = [directory / "data.pt"]
    files.extend(actor / f"{kind}_world_size_{size}_rank_{rank}.pt"
                 for rank in range(size) for kind in ("model", "optim", "extra_state"))
    missing = [str(p) for p in files if not p.is_file() or not p.stat().st_size]
    if missing:
        raise ValueError(f"Incomplete checkpoint: {missing}")
    if not (actor / "huggingface/config.json").is_file():
        raise ValueError("Missing exported HF configuration")
    return {"step": step, "world_size": size, "path": str(directory.resolve())}


def latest_checkpoint(root, step=None):
    root = Path(root)
    marker = root / "latest_checkpointed_iteration.txt"
    if not marker.is_file():
        raise ValueError(f"Missing completion marker: {marker}")
    completed = int(marker.read_text().strip())
    if step is not None:
        if step <= 0 or step > completed:
            raise ValueError("Requested checkpoint is not recorded as completed")
        return inspect_checkpoint(root, step)
    candidates = sorted((int(p.name.removeprefix("global_step_")) for p in root.glob("global_step_*")
                         if p.is_dir() and p.name.removeprefix("global_step_").isdigit()), reverse=True)
    for candidate in candidates:
        if candidate <= completed:
            try:
                return inspect_checkpoint(root, candidate)
            except (ValueError, KeyError, OSError):
                continue
    raise ValueError(f"No complete checkpoint at or before marker step {completed}")
