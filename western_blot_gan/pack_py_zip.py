"""Package directory-info-preserved .py-only source code zip for homework submission."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zip all .py source files while preserving directory structure (homework submission format)."
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        default=".",
        help="Root directory of your source code (default: current directory).",
    )
    parser.add_argument(
        "--output-zip",
        type=str,
        default="../hw4_western_blot_gan_py_only.zip",
        help="Output zip file path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_root = Path(args.source_dir).resolve()
    out_zip = Path(args.output_zip).resolve()

    excluded_dirs = {"__pycache__", ".git", ".venv", "venv", "data", "outputs"}
    py_files = sorted(
        p
        for p in src_root.rglob("*.py")
        if not any(part in excluded_dirs for part in p.relative_to(src_root).parts)
    )

    if not py_files:
        raise RuntimeError(f"No .py files found under '{src_root}'.")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in py_files:
            arcname = Path(src_root.name) / file_path.relative_to(src_root)
            zf.write(file_path, arcname=arcname)
            print(f"  + {arcname}")

    print(f"[Pack] Created '{out_zip}' with {len(py_files)} .py file(s).")


if __name__ == "__main__":
    main()
