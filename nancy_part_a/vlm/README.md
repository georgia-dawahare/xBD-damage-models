# Zero-shot VLM: Qwen2.5-VL-3B

Classify building damage from the prepared before/after crops without project-specific model training. The prompt is selected on validation buildings, fixed, and then evaluated on all usable test buildings.

The completed run scores **53,137 test buildings in 107 chunks**, using prompt `9ca183b3`. The VLM is an experimental comparison baseline; assess it using per-class F1 and macro-F1, not accuracy alone.

## Code and inputs

| File | Purpose |
| --- | --- |
| `download_model.py` | Download model weights and record the model revision |
| `run.py` | Prompt, run planning, prediction checkpoints, and CSV merge |
| `chunks.py` | Select usable buildings by split and divide them into chunks |
| `check_vlm.py` | Test chunking, checkpoint/resume, and merge logic without loading the model |
| `requirements.txt` | Transformers and Accelerate versions |
| `Review_VLM_Results.ipynb` | Review validation comparisons, final-test scores, examples, and limitations |

Inputs are `buildings_slim.parquet` and its crops. Selection is `split == requested_split` and `usable_for_training == True`. Buildings are sorted by ID and divided into chunks of 500; the last chunk may be smaller. These chunks distribute the workload, not create new dataset splits.

The model scores the next answer token for A/B/C/D and normalizes those four scores. They are model scores, **not calibrated damage probabilities**.

## Environment

Run all commands from `nancy_part_a/`. Use the separate VLM environment, with PyTorch, the data packages, and `vlm/requirements.txt` installed. To create it using the existing Python 3.11 interpreter:

```bash
"/scratch/$USER/venvs/xbd-python311/bin/python" -m venv "/scratch/$USER/venvs/xbd-vlm"
source "/scratch/$USER/venvs/xbd-vlm/bin/activate"
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-data.txt -r vlm/requirements.txt
python -m vlm.download_model \
  --dest "/scratch/$USER/models/Qwen2.5-VL-3B-Instruct"
```

If already installed, only activate it:

```bash
source "/scratch/$USER/venvs/xbd-vlm/bin/activate"
mkdir -p logs
```

The downloaded model is used offline during prediction. Defaults are `/scratch/$USER/xbd` for data, `/scratch/$USER/models/Qwen2.5-VL-3B-Instruct` for weights, and `/scratch/$USER/xbd_vlm` for outputs. Override them with `XBD_ROOT`, `XBD_MODEL_PATH`, and `XBD_VLM_OUT`.

## Validation

Plan and score the first 500 usable validation buildings on A100:

```bash
bash scripts/run_vlm.sh plan validation
sbatch --export=ALL --partition=c12m85-a100-1 \
  hpc/vlm.sbatch chunk validation 0
```

After the job completes, combine the saved validation subset:

```bash
bash scripts/run_vlm.sh merge validation --allow-missing
```

Review it in `vlm/Review_VLM_Results.ipynb`. Each prompt version gets a separate folder. Compare prompts on the same validation IDs, then freeze the selected prompt before test evaluation.

## Full test evaluation

With the VLM environment activated, plan the full usable test group and submit all its chunks. The two-job concurrency limit controls simultaneous GPU use.

```bash
bash scripts/run_vlm.sh plan test

tag=$(python -c 'from vlm.run import prompt_sha256; print(prompt_sha256()[:8])')
plan="${XBD_VLM_OUT:-/scratch/$USER/xbd_vlm}/test/prompt_$tag/run.json"
chunks=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["n_chunks"])' "$plan")

sbatch --export=ALL --partition=c12m85-a100-1 \
  --time=00:20:00 --array="0-$((chunks - 1))%2" \
  hpc/vlm.sbatch chunk test
```

The command explicitly requests A100; the batch file's default partition is L4. The 20-minute request is a per-chunk limit. Do not switch branches or edit model code while jobs are queued/running.

After every chunk completes, merge:

```bash
bash scripts/run_vlm.sh merge test
```

The merge requires every planned building exactly once and an unchanged slim table. Test results are for final reporting, not further prompt selection.

Each completed building is saved immediately. To resume chunk `K`, replace `K` with its number:

```bash
sbatch --export=ALL --partition=c12m85-a100-1 --array=K \
  hpc/vlm.sbatch chunk test
```

Completed chunks skip inference. A malformed partial CSV row is rejected for inspection rather than silently reused.

## Outputs

Results live under `$XBD_VLM_OUT/<split>/prompt_<hash>/`, defaulting to `/scratch/$USER/xbd_vlm/`.

| File | Contents |
| --- | --- |
| `run.json` | Exact prompt, model revision, data checksum, building-list fingerprint, class order, and chunk settings |
| `chunk_KKK.csv` | Per-building prediction checkpoints for one chunk |
| `predictions.csv` | Complete merged predictions for teammate evaluation |
| `predictions_partial.csv` | Incomplete subset produced only with `--allow-missing` |
| `merge_summary.json` | Coverage, completeness, and mean prediction time; does not contain accuracy/F1 |

`predictions.csv` columns:

| Columns | Meaning |
| --- | --- |
| `building_id` | Join key for the prepared full/slim tables |
| `p_no_damage`, `p_minor`, `p_major`, `p_destroyed` | Four normalized answer-token scores |
| `pred_label`, `label` | Predicted and true class: 0=no damage, 1=minor, 2=major, 3=destroyed |
| `seconds` | Time to process that building |
| `disaster`, `peril_type` | Event and disaster type for breakdowns |

Use the executed review notebook for accuracy, macro-F1, class-level results, and error examples. For comparisons with CNN/DINOv2, match building IDs. Peril breakdowns from this run cover the standard test group; they do not cover extra training-folder buildings in a larger held-out-peril experiment.

## Check processing logic

```bash
python -m vlm.check_vlm
```

This creates temporary toy data and deterministic test scores to verify chunk coverage, saving, restarting, and merging. It is a software check, not a model-accuracy experiment. No GPU or model weights are used.
