#!/usr/bin/env python3
"""Filter upstream DAM-1.5M or Fine-Grained-456K JSON using audited keep-indices.

The keep-indices JSON may be either:
  - a plain JSON list of 0-based integer row indices, e.g. [0, 3, 7, ...], or
  - a JSON object containing ``kept_indices`` (list of 0-based ints) and optional
    ``kept_ids`` (list of sample IDs) for cross-checking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_indices(path: Path) -> tuple[set[int], set[str] | None]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {int(i) for i in payload}, None
    if isinstance(payload, dict) and "kept_indices" in payload:
        indices = {int(i) for i in payload["kept_indices"]}
        ids = {str(x) for x in payload["kept_ids"]} if "kept_ids" in payload else None
        return indices, ids
    raise ValueError(f"Unsupported keep-indices schema in {path}")


def rewrite_image_path(record: dict[str, Any], strip_prefix: str | None, image_root: Path | None) -> dict[str, Any]:
    if not strip_prefix and image_root is None:
        return record
    img = record.get("image")
    if not isinstance(img, str):
        return record
    if strip_prefix and img.startswith(strip_prefix):
        img = img[len(strip_prefix):].lstrip("/")
    if image_root is not None and not Path(img).is_absolute():
        img = str(image_root / img)
    if img != record.get("image"):
        record = dict(record)
        record["image"] = img
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Upstream raw annotation JSON array")
    parser.add_argument("--indices", type=Path, required=True, help="Audited keep-indices JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output filtered JSON path")
    parser.add_argument("--strip-prefix", type=str, default=None, help="Optional prefix to strip from record['image']")
    parser.add_argument("--image-root", type=Path, default=None, help="Optional root prepended to relative record['image']")
    args = parser.parse_args()

    kept_indices, kept_ids = load_indices(args.indices)
    records = json.loads(args.source.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON array in {args.source}")

    selected: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        if idx not in kept_indices:
            continue
        if kept_ids is not None and "id" in rec and str(rec["id"]) not in kept_ids:
            raise ValueError(f"Row {idx} id={rec['id']!r} not found in kept_ids; check upstream source version.")
        selected.append(rewrite_image_path(rec, args.strip_prefix, args.image_root))

    if len(selected) != len(kept_indices):
        raise ValueError(
            f"Expected {len(kept_indices)} kept rows, matched {len(selected)} out of {len(records)} source rows."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(selected)} / {len(records)} audited records to {args.output}")


if __name__ == "__main__":
    main()
