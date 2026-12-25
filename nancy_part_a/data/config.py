"""Shared table names, columns and label/split rules."""

FULL_TABLE = "buildings_full.parquet"
SLIM_TABLE = "buildings_slim.parquet"

LABELS = {"no-damage": 0, "minor-damage": 1, "major-damage": 2, "destroyed": 3}
SPLITS = {
    "train": "train", "tier3": "train", "test": "validation",
    "hold": "test", "holdout": "test",
}

# All original source columns are appended to these convenient project fields.
FULL_CORE_COLUMNS = [
    "building_id", "scene_id", "disaster", "peril_type", "before_path",
    "after_path", "damage", "split", "is_sample", "before_scene_path",
    "after_scene_path", "outline_wkt", "source_split", "source_uid",
    "usable_for_training", "quality_issues",
]

# The reference's image-path/answer idea, extended for paired images and our
# shared experiments. Both tables retain every row; the loader filters flags.
SLIM_COLUMNS = [
    "building_id", "scene_id", "disaster", "peril_type", "before_path",
    "after_path", "damage", "split", "source_split", "is_sample",
    "usable_for_training", "quality_issues",
]

CROP_SIZE = 224
CROP_PADDING = 1.5
CROP_MIN_BUILDING_SIDE = 16
SAMPLE_PER_GROUP = 40
SEED = 2271
