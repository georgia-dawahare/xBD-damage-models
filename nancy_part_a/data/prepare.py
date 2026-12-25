"""Prepare crops, then publish full and slim building tables."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

from .build_buildings import build
from .config import (
    CROP_MIN_BUILDING_SIDE, CROP_PADDING, CROP_SIZE,
    FULL_TABLE, SAMPLE_PER_GROUP, SLIM_TABLE,
)
from .crop_utils import check_crop_settings, save_crops
from .tables import file_sha256, write_tables


def default_workers():
    """Slurm sets SLURM_CPUS_PER_TASK inside a job; elsewhere use one process."""
    return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))


def write_package(frame, output_root, source_root, record, size=CROP_SIZE, workers=1):
    output_root, source_root = Path(output_root), Path(source_root)
    output_root.mkdir(parents=True, exist_ok=True)
    config = {
        "size": size, "padding": CROP_PADDING,
        "minimum_box_side": CROP_MIN_BUILDING_SIDE,
    }
    previous = output_root / "preparation.json"
    if previous.exists() and json.loads(previous.read_text()).get("crop_settings") != config:
        raise RuntimeError("Existing crop settings differ. Use a new output folder.")

    # Settings are recorded in crops/ before the first crop is cut (see check_crop_settings).
    check_crop_settings(output_root, config)
    # Tables are published only when every referenced building crop is ready.
    save_crops(frame, source_root, output_root, size, workers)
    tables = write_tables(frame, output_root)
    report = dict(
        record, delivered_buildings=len(frame), crop_settings=config,
        tables=tables, input_root=str(source_root), command=sys.argv,
        software={"python": sys.version, **{
            name: version(name) for name in ("pandas", "pyarrow", "Pillow", "shapely", "numpy")
        }},
    )
    code_root = Path(__file__).resolve().parent.parent
    report["code_sha256"] = {
        path.relative_to(code_root).as_posix(): file_sha256(path)
        for folder in ("data", "scripts", "hpc")
        for path in sorted((code_root / folder).rglob("*"))
        if path.is_file() and path.suffix in (".py", ".sh", ".sbatch")
    }
    manifest = source_root / "raw" / "download_manifest.json"
    if manifest.exists():
        report["data_source"] = json.loads(manifest.read_text())
    try:
        report["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=code_root,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        report["git_status"] = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=code_root, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        report["git_commit"] = "NOT_IN_GIT"
    temporary = previous.with_suffix(".partial.json")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(previous)
    (output_root / "README.md").write_text(
        "# Prepared xBD buildings\n\n"
        f"- {FULL_TABLE}: every building and all discovered original fields, as columns.\n"
        f"- {SLIM_TABLE}: the same buildings with the 12 fields needed for shared model loading and evaluation.\n"
        "Both tables share identical IDs, row order, split assignments and crop paths.\n"
        "Original JSON files retain the source structure; whole-JSON copies are not repeated in table rows.\n"
        "usable_for_training selects rows with usable crops and one of the four damage labels.\n"
        "Problem records remain flagged in both tables. Crop paths are relative to this folder.\n"
        "Crops sit in 256 subfolders, crops/<first two ID characters>/; crops/crop_settings.json records how they were cut.\n"
        "Original scene paths in the full table resolve at the full dataset root.\n"
        "The model loader reads the slim table by default. The full table supports metadata analysis and the map demo.\n"
        "preparation.json records settings, source information and checksums for both tables.\n"
        "The development sample is not a representative final evaluation set.\n"
        "Source: xBD/xView2, https://arxiv.org/abs/1911.09296 . Preserve original dataset terms and attribution.\n"
    )
    print(f"PACKAGE_OK: {len(frame)} buildings; full and slim tables in {output_root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("sample", "full"), default="full")
    parser.add_argument("--per-group", type=int, default=SAMPLE_PER_GROUP)
    parser.add_argument("--size", type=int, default=CROP_SIZE)
    parser.add_argument("--workers", type=int, default=default_workers(),
                        help="parallel crop processes (default: Slurm CPUs, else 1)")
    args = parser.parse_args()
    if args.per_group <= 0 or args.size <= 0 or args.workers <= 0:
        parser.error("Size, per-group and workers must be positive.")
    root = args.root.resolve()
    frame, record = build(root, args.per_group)
    write_package(frame.loc[frame.is_sample], root / "sample", root, record, args.size, args.workers)
    if args.mode == "full":
        write_package(frame, root, root, record, args.size, args.workers)


if __name__ == "__main__":
    main()
