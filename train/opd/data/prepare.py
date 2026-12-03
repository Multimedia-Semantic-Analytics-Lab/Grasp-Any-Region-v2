"""Mix prepared region/general parquet into exact caption+region+general batches."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile

from train.opd.data.schema import pool, validate_row


def mix_rows(rows, counts=(8, 8, 8), seed=42):
    pools = {name: [] for name in ("caption", "region", "general")}
    for row in rows:
        pools[pool(row)].append(row)
    steps = []
    rng = random.Random(seed)
    for name, count in zip(pools, counts, strict=True):
        if count <= 0 or len(pools[name]) % count:
            raise ValueError(f"{name} pool cannot form complete batches of {count}")
        steps.append(len(pools[name]) // count)
        rng.shuffle(pools[name])
    if len(set(steps)) != 1 or not steps[0]:
        raise ValueError(f"Pool counts do not match batch ratio: {steps}")
    mixed = []
    for step in range(steps[0]):
        batch = []
        for name, count in zip(pools, counts, strict=True):
            batch.extend(pools[name][step * count:(step + 1) * count])
        rng.shuffle(batch)
        mixed.extend(batch)
    return mixed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--region", type=Path, required=True)
    p.add_argument("--general", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--counts", type=int, nargs=3, default=[8, 8, 8], metavar=("CAPTION", "REGION", "GENERAL"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq
    if args.output.exists():
        raise FileExistsError(args.output)
    region = pq.read_table(args.region).to_pylist()
    general = pq.read_table(args.general).to_pylist()
    if any(r["data_source"] != "region" for r in region) or any(r["data_source"] != "wholeimage" for r in general):
        raise ValueError("Input files must contain exclusively the named teacher source")
    rows = region + general
    for row in rows:
        validate_row(row)
    mixed = mix_rows(rows, tuple(args.counts), args.seed)
    table = pa.Table.from_pylist(mixed)
    if table.to_pylist() != mixed:
        raise ValueError("Parquet conversion changed source fields; normalize input schemas first")
    batch_size = sum(args.counts)
    report = {"rows": len(mixed), "pools": dict(Counter(pool(r) for r in mixed)),
              "batch_counts": args.counts, "steps": len(mixed) // batch_size, "seed": args.seed,
              "loader_shuffle": False, "source_files": [str(args.region.resolve()), str(args.general.resolve())],
              "content_sha256": hashlib.sha256(json.dumps(mixed, sort_keys=True).encode()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.", dir=args.output.parent))
    try:
        pq.write_table(table, staging / "train.parquet", row_group_size=batch_size * 20)
        pq.write_table(table.slice(0, batch_size * 2), staging / "smoke.parquet")
        (staging / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        staging.rename(args.output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
