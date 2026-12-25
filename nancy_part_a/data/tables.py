"""Write and check the full and slim views of the same buildings."""
import hashlib
from pathlib import Path

import pandas as pd

from .config import FULL_TABLE, SLIM_COLUMNS, SLIM_TABLE


def write_tables(frame, output_root):
    """Write both views after crops exist; the run record is published last."""
    output_root = Path(output_root)
    if {"source_before_json", "source_after_json"} & set(frame.columns):
        raise ValueError("Duplicate JSON snapshot columns must not be published.")
    if not frame.building_id.is_unique:
        raise ValueError("Building IDs must be unique.")
    tables = {}
    for name, columns in ((FULL_TABLE, list(frame.columns)), (SLIM_TABLE, SLIM_COLUMNS)):
        target = output_root / name
        temporary = target.with_suffix(".partial.parquet")
        frame.loc[:, columns].to_parquet(temporary, index=False)
        temporary.replace(target)
        tables[name] = {
            "rows": len(frame), "columns": columns,
            "sha256": file_sha256(target), "bytes": target.stat().st_size,
        }
    return tables


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_tables(root):
    """Verify identical rows, values and order for all shared fields."""
    root = Path(root)
    full = pd.read_parquet(root / FULL_TABLE)
    slim = pd.read_parquet(root / SLIM_TABLE)
    if slim.columns.tolist() != SLIM_COLUMNS:
        raise ValueError("Slim table has an unexpected schema.")
    if {"source_before_json", "source_after_json"} & set(full.columns):
        raise ValueError("Full table contains duplicate JSON snapshots.")
    pd.testing.assert_frame_equal(full[SLIM_COLUMNS], slim)
    if not full.building_id.is_unique:
        raise ValueError("Duplicate building IDs.")
    return full, slim
