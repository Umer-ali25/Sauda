"""Zip the repo for upload to Kaggle as a dataset (the notebook finds it under /kaggle/input).

    uv run python scripts/package_kaggle.py      # -> dist/sauda-kaggle.zip

Leaves out secrets, virtualenvs, caches, raw downloads, local runs and raw self-play logs.
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "sauda-kaggle.zip"
EXCLUDE_DIRS = {
    ".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", "runs", "dist", "raw",
    "generated", ".claude",
}  # fmt: skip
EXCLUDE_FILES = {".env"}
EXCLUDE_SUFFIXES = {".gguf", ".safetensors"}  # model files are never needed for training


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            rel = path.relative_to(ROOT)
            if (
                any(part in EXCLUDE_DIRS for part in rel.parts)
                or path.name in EXCLUDE_FILES
                or path.suffix in EXCLUDE_SUFFIXES
            ):
                continue
            if rel.parts[:2] == ("reports", "runs"):
                continue
            if path.is_file():
                zf.write(path, Path("sauda") / rel)
                count += 1
    print(f"Wrote {count} files to {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    if not (ROOT / "data" / "processed" / "train.jsonl").exists():
        print("WARNING: data/processed/train.jsonl is missing; run scripts/build_dataset.py first")


if __name__ == "__main__":
    main()
