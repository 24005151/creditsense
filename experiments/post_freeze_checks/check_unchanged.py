"""Prove the side experiments changed nothing else in the project.

python experiments/post_freeze_checks/check_unchanged.py snapshot   # before running anything
python experiments/post_freeze_checks/check_unchanged.py verify     # afterwards

The snapshot records a SHA-256 fingerprint of every project file outside this folder. data/processed/test.csv is
never opened, not even to fingerprint it: only its size and modification time are recorded.
Skipped: .git, .venv, caches, notebook checkpoints and macOS .DS_Store files.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "results" / "fingerprint_before.json"
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".mypy_cache", ".ruff_cache"}
SKIP_FILES = {".DS_Store"}


def project_root():
    env = os.environ.get("CREDITSENSE_ROOT")
    candidates = [Path(env).expanduser()] if env else list(HERE.parents)
    for candidate in candidates:
        if (candidate / "src" / "core" / "config.py").is_file():
            return candidate.resolve()
    raise SystemExit("Could not find the CreditSense project.")


def fingerprint(root):
    reserved = (root / "data" / "processed" / "test.csv").resolve()
    files = {}
    for folder, dirs, names in os.walk(root):
        folder = Path(folder)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and (folder / d).resolve() != HERE]
        for name in names:
            path = folder / name
            if name in SKIP_FILES or path.is_symlink():
                continue
            relative = str(path.relative_to(root))
            if path.resolve() == reserved:
                info = path.stat()
                files[relative] = f"not opened: {info.st_size} bytes, modified {info.st_mtime_ns}"
                continue
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            files[relative] = digest.hexdigest()
    return files


def snapshot():
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    files = fingerprint(project_root())
    SNAPSHOT.write_text(json.dumps(files, indent=1, sort_keys=True), encoding="utf-8")
    print(f"Recorded {len(files)} project files in {SNAPSHOT.relative_to(HERE)}.")


def verify():
    if not SNAPSHOT.is_file():
        raise SystemExit("No snapshot yet: run 'snapshot' before the experiments.")
    before = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    after = fingerprint(project_root())
    changed = sorted(k for k in before.keys() & after.keys() if before[k] != after[k])
    added = sorted(after.keys() - before.keys())
    removed = sorted(before.keys() - after.keys())
    report = dict(files_checked=len(before), changed=changed, added=added, removed=removed,
                  unchanged=not (changed or added or removed))
    (SNAPSHOT.parent / "fingerprint_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    if report["unchanged"]:
        print(f"OK: all {len(before)} project files outside this folder are unchanged.")
    else:
        print("WARNING: project files changed outside this folder:")
        for label in ("changed", "added", "removed"):
            for name in report[label]:
                print(f"  {label}: {name}")
    return report["unchanged"]


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "snapshot":
        snapshot()
    elif action == "verify":
        sys.exit(0 if verify() else 1)
    else:
        raise SystemExit("Use: check_unchanged.py snapshot | verify")
