# xBD data preparation and VLM experiment

Prepare paired building pictures and shared tables for building-damage classification. Data preparation and the zero-shot VLM test run have completed on NYU HPC. Each main table retains **425,368 building rows across train, validation, and test**, including unusable records. The VLM scored **53,137 eligible test buildings**, selected using the Boolean column `usable_for_training` described below.

## Structure

| Folder       | Purpose                                                                                                     |
| ------------ | ----------------------------------------------------------------------------------------------------------- |
| `data/`    | Download, extraction, building records, quality flags, crop preparation, table writing, and PyTorch loading |
| `scripts/` | Environment setup and commands that launch processing stages                                                |
| `hpc/`     | Slurm CPU/GPU resource requests                                                                             |
| `docs/`    | Prepared-data overview notebook                                                                             |
| `vlm/`     | Zero-shot model, chunked prediction, and results review; see [VLM instructions](vlm/README.md)               |

## Prepared data

The completed dataset is at **`/scratch/<netid>/xbd/` on NYU's cloud bursting cluster**. Teammates use this exact path; substituting their own NetID points to a different folder. A separate preparation defaults to `/scratch/$USER/xbd/`.

```text
xbd/
  buildings_full.parquet   All building rows and retained original metadata
  buildings_slim.parquet   The same rows with 12 shared model-input fields
  crops/                  Before/after PNGs, grouped by building-ID prefix
    crop_settings.json    Recorded crop settings
  sample/                 Smaller development package: both tables and its crops
  raw/                    Original images, labels, download and extraction records
  preparation.json        Source/code versions, settings, quality counts, checksums
```

One row represents one annotated building in a before/after scene pair. Both tables share the same IDs, order, labels, splits, flags, and crop paths. Slim means fewer columns, not fewer buildings.

| Slim fields                                 | Meaning                                                                                                 |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `building_id`, `scene_id`               | Building-record key and original scene pair                                                             |
| `before_path`, `after_path`, `damage` | Crop paths and source damage label; unusable rows can have missing paths or invalid/unclassified labels |
| `disaster`, `peril_type`                | Named event and disaster type                                                                           |
| `split`, `source_split`, `is_sample`  | Project split, original source folder, development-sample membership                                    |
| `usable_for_training`, `quality_issues` | Eligibility for labeled modeling/evaluation and retained quality flags                                  |

The full table also contains source UIDs, original scene paths, pixel outlines, and `source_before/...` / `source_after/...` metadata. Mixed-type source fields may be JSON text; `preparation.json` records those encodings. Original JSON files preserve the source structure.

### Required row filter for training, validation, and test

**Both Parquet tables contain an actual Boolean column named `usable_for_training`. Use only rows where it is `True` for supervised training, validation, and test evaluation.** The name applies to all three splits, not just training. Reading a Parquet file directly does not apply this filter automatically.

Our preparation code creates this column in [data/build_buildings.py](data/build_buildings.py); it is not an original xBD field. A row is `True` only when all of these conditions hold:

- `damage` is `no-damage`, `minor-damage`, `major-damage`, or `destroyed`.
- A matching before-disaster building annotation exists.
- Both before/after source images are available.
- The before-disaster outline passes the geometry checks and defines a crop that overlaps the image.

Rows marked `False` remain in both tables to preserve their source information and explain exclusions. They must be excluded from these labeled model runs. Some still have crops, for example an unclassified building with valid imagery but no valid damage label. **Having crop paths does not by itself make a row eligible.**

`quality_issues` is a separate text column containing semicolon-separated flags, or an empty string when no issues were recorded:

| Flag                                                         | Effect on eligibility                                                    |
| ------------------------------------------------------------ | ------------------------------------------------------------------------ |
| `missing_or_unusable_damage`                               | `False`: no valid four-class label                                     |
| `missing_matching_before_building`                         | `False`: no matching before annotation                                 |
| `missing_picture_pair`                                     | `False`: one or both source images are missing                         |
| `unusable_outline`                                         | `False`: outline fails the geometry checks                             |
| `outline_outside_picture`                                  | `False`: outline does not overlap the image                            |
| `very_small`, `touches_image_edge`, `repaired_outline` | Informational only; the row remains eligible if all required checks pass |

**Filter on `usable_for_training`, not on an empty `quality_issues` value.** Informational flags can appear on usable rows, including alongside a blocking flag on an unusable row. `True` means the row meets the input/label requirements; it does not guarantee sharp imagery or a perfectly accurate source annotation. `is_sample` is independent: it marks development-sample membership, not eligibility or the train/validation/test split.

## Splits and pictures

| Original source folder               | Project split  |
| ------------------------------------ | -------------- |
| `train`, `tier3`                 | `train`      |
| `test`                             | `validation` |
| `hold` (`holdout` also accepted) | `test`       |

No new random train/validation/test split is made. The development sample selects up to 40 usable buildings per split/peril/damage group with seed 2271. It is for development, not representative final evaluation.

Crops are 224×224 RGB. Both dates use the same pixel box, with side length `1.5 × max(building width, building height, 16)`. Crop paths resolve from their table's folder: the main dataset root or `sample/`. Original scene paths resolve from the main dataset root.

## Access the existing dataset on HPC

1. Sign in with your own account through the [NYU bursting portal](https://ood.burst.hpc.nyu.edu/) and open a Terminal in your session. The path above belongs to this cluster, not your laptop or another NYU HPC filesystem.
2. After the dataset owner completes the sharing setup, verify access from your own account:

   ```bash
   ls -l /scratch/<netid>/xbd/buildings_slim.parquet
   head -c 1 /scratch/<netid>/xbd/buildings_slim.parquet > /dev/null \
     && echo "SHARED_TABLE_READ_OK"
   ```
3. Use your own checkout of this repository and your own Python environment with PyTorch and `requirements-data.txt` installed. Run the loading examples below from your checkout's `nancy_part_a/` folder. Reusing the prepared dataset does not require downloading, extracting, or preparing it again.

The sharing setup gives all users on this cluster read access to `xbd/`, including the tables, crops, and development sample, without write access. It allows traversal through `/scratch/<netid>` without listing that parent folder.  If the check fails with `Permission denied`, ask the dataset owner to check permissions.

Keep training checkpoints, features, predictions, and other new outputs in your own scratch folder. Do not write into the shared dataset. The access check confirms reading the slim table; the loader example below also reads an actual crop pair.

## Load data for teammates' models

Run from `nancy_part_a/` in an environment containing PyTorch and `requirements-data.txt` packages:

```python
from data.dataset import XBDataset

root = "/scratch/<netid>/xbd"  # Nancy's shared dataset, not your own /scratch/$USER.
train = XBDataset(root, split="train", with_meta=True)
validation = XBDataset(root, split="validation", with_meta=True)
test = XBDataset(root, split="test", with_meta=True)

print(len(train), len(validation), len(test))
before, after, label, metadata = train[0]
building_id = metadata["building_id"]
```

**`XBDataset` reads the slim table and automatically selects the requested split AND `usable_for_training == True`.** No additional eligibility filtering is needed when using this loader. The completed dataset contains 53,850 eligible validation buildings and 53,137 eligible test buildings; these are counts after filtering, not the total retained rows in each split.

Images are tensors in `[0, 1]`; labels are `0=no damage`, `1=minor`, `2=major`, `3=destroyed`. Model owners apply normalization and paired augmentations. Change the root to `/scratch/<netid>/xbd/sample` for development. `held_out_peril` applies the shared leave-one-peril-out selection in `data/splits.py`; use the same setting across model splits. Eligibility filtering still applies with that setting.

If writing a custom loader, apply the equivalent filter explicitly:

```python
from pathlib import Path
import pandas as pd

root = Path("/scratch/<netid>/xbd")
table = pd.read_parquet(root / "buildings_slim.parquet")
usable = table.loc[table["usable_for_training"].eq(True)]
train_rows = usable.loc[usable["split"].eq("train")]
validation_rows = usable.loc[usable["split"].eq("validation")]
test_rows = usable.loc[usable["split"].eq("test")]

print(table.groupby("split")["usable_for_training"].agg(
    retained_rows="size", eligible_rows="sum"
))
```

This example uses the ordinary project splits. Custom loaders must also map the `damage` strings to the four numeric labels above and resolve relative crop paths against `root`, for example `root / row.before_path`. Do not make a new random split or apply an additional quality-flag exclusion when comparing models on the shared evaluation set.

## Rebuild the dataset (optional)

These commands are for creating a separate dataset, not for using the existing shared preparation. Run from `nancy_part_a/` inside a CPU session with your own output folder. Use Python 3.10–3.12; the example assumes you already have the Python 3.11 interpreter at the path shown.

```bash
XBD_PYTHON="/scratch/$USER/venvs/xbd-python311/bin/python" bash scripts/setup_data.sh
source "/scratch/$USER/venvs/xbd-data/bin/activate"
bash scripts/check_data.sh synthetic
bash scripts/submit_data_jobs.sh
```

The submission script queues download → extraction → preparation. CPU jobs request 8 CPUs and 16 GB; stage time limits are 4 h, 4 h, and 12 h. Output defaults to `/scratch/$USER/xbd`; set `XBD_ROOT` to use another location you own. Allow about 100 GB and 900,000 files when retaining downloaded pieces.

To run only preparation:

```bash
mkdir -p logs
sbatch --export=ALL --time=12:00:00 hpc/data.sbatch prepare
```

Completed downloads and extracted files can be reused. Preparation reuses valid crops only when recorded crop settings match. Use a separate output folder for different crop settings. `XBD_DELETE_PARTS=1` optionally removes archive pieces after verified extraction.

## Review and checks

- [Prepared-data review](docs/Review_Prepared_Data.ipynb): shapes, fields, missing values, split/sample counts, class balance, flags, and picture pairs. Reads existing files only. In the first code cell, teammates must set `ROOT = Path("/scratch/<netid>/xbd")` and point `DATA_PYTHON` to their own environment's Python with `requirements-data.txt` installed.
- `bash scripts/check_data.sh synthetic`: temporary synthetic-data checks for preparation and restart logic.
- `bash scripts/check_data.sh loader "/scratch/<netid>/xbd/sample"`: read-only checks of the shared sample tables and real PyTorch loader; requires PyTorch. Use `/scratch/<netid>/xbd` for a larger check with sufficient memory.
- [VLM results review](vlm/Review_VLM_Results.ipynb): validation comparison, final-test scores, and limitations.

Keep code and executed review notebooks in Git. Store dataset files, crops, model weights, and prediction files in the team's agreed data storage. Use `preparation.json` and each VLM `run.json` to identify the data, settings, and versions used.

Sources: [xBD paper](https://arxiv.org/abs/1911.09296), [dataset mirror](https://huggingface.co/datasets/Dhruv-18123/xView2), [split reference](https://github.com/michal2409/xView2). Preserve the original dataset terms and attribution.
