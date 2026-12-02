"""Freeze non-ignored source files and working-tree provenance for a CRC run."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def snapshot(work):
    work = work.resolve()
    if work == ROOT or ROOT in work.parents:
        raise ValueError("CRC storage must be outside the checkout")
    target = Path(tempfile.mkdtemp(prefix="source-", dir=work))
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    ).decode().split("\0")
    hashes = {}
    for name in sorted(set(names) - {""}):
        src = ROOT / name
        if not src.exists():
            continue
        if src.is_symlink() or ROOT not in src.resolve().parents:
            raise ValueError(f"Cannot snapshot source symlink: {name}")
        dst = target / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        hashes[name] = hashlib.sha256(dst.read_bytes()).hexdigest()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    (target / "snapshot.json").write_text(json.dumps({"revision": revision, "files": hashes}, indent=2))
    (target / "working-tree.patch").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT))
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    snapshot(parser.parse_args().work)
