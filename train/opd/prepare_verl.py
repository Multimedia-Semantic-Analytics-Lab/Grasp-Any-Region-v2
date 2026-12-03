"""Apply the versioned GAR patch to a clean checkout of the pinned verl baseline."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

BUNDLE = Path(__file__).parent / "verl_patch"


def verify(checkout):
    manifest = json.loads((BUNDLE / "manifest.json").read_text())
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if head != manifest["base_commit"]:
        raise ValueError(f"verl HEAD must be {manifest['base_commit']}; got {head}")
    failures = [name for name, expected in manifest["files"].items()
                if not (checkout / name).is_file() or hashlib.sha256((checkout / name).read_bytes()).hexdigest() != expected]
    if failures:
        raise ValueError(f"verl is not the bundled GAR revision: {failures}")
    return manifest


def prepare(checkout, check_only=False):
    checkout = Path(checkout).resolve()
    manifest = json.loads((BUNDLE / "manifest.json").read_text())
    patch = BUNDLE / "gar_mopd.patch"
    if hashlib.sha256(patch.read_bytes()).hexdigest() != manifest["patch_sha256"]:
        raise ValueError("Bundled patch checksum mismatch")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if head != manifest["base_commit"]:
        raise ValueError(f"Use the exact baseline {manifest['base_commit']}; got {head}")
    try:
        verify(checkout)
        return "already applied and verified"
    except ValueError:
        pass
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=checkout):
        raise ValueError("Checkout has local changes or a partial patch; use a fresh checkout")
    subprocess.run(["git", "apply", "--check", str(patch)], cwd=checkout, check=True)
    if check_only:
        return "patch applies cleanly"
    subprocess.run(["git", "apply", str(patch)], cwd=checkout, check=True)
    verify(checkout)
    return "applied and verified"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    print(f"{args.checkout}: {prepare(args.checkout, args.check)}")


if __name__ == "__main__":
    main()
