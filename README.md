# Do building-damage models transfer to unseen disaster types?

Group final project for NYU Courant's CSCI-GA 2271 Computer Vision (Fall 2026). We classify the damage to individual buildings in before/after satellite images from the [xBD dataset](https://arxiv.org/abs/1911.09296) into four levels (no damage, minor, major, destroyed) and ask two questions:

1. Does a model still work on a type of disaster (wildfire, flood, hurricane, earthquake) that it never saw in training?
2. Can a model's own confidence tell us which predictions a person should double-check?

We compared three approaches on the same 53,137 test buildings: a Siamese CNN trained from scratch, a pretrained DINOv2 encoder with a trained classification head, and a zero-shot vision-language model (Qwen2.5-VL-3B).

## Results

All numbers below come from the saved prediction files and the scoring code in `georgia_part_d/`. Brackets are 95% intervals from a bootstrap over image scenes. The full write-up is in [`report/main.tex`](report/main.tex).

| | Macro-F1 | Accuracy |
|---|---|---|
| Always predict "no damage" | 0.208 | 71.5% |
| Zero-shot VLM | 0.217 | 65.5% |
| Siamese CNN | 0.750 [0.714, 0.777] | 86.0% |
| DINOv2 | 0.753 [0.722, 0.777] | 86.4% |

- **The CNN and DINOv2 tie.** Pretraining gave no measurable advantage here, and the two models get the same buildings wrong: 5,119 buildings are misclassified by both, mostly in three hurricanes (Harvey, Michael and Matthew).
- **Leaving a disaster type out of training hurts that type.** Macro-F1 on the held-out type fell by 0.029 (earthquake) to 0.299 (hurricane) for DINOv2, and by 0.043 for the CNN on wildfire. Scores on the other types barely moved.
- **Confidence is a useful review signal for the trained models.** Sending the least-confident 20% of buildings to a person catches 62% of the CNN's errors and 65% of DINOv2's (random review catches 20%). It still catches 70% for a CNN tested on wildfire after being trained without it. The zero-shot model's confidence is no better than random.
- **Most mistakes are about whether a building is damaged at all**, not how badly: 69% of the trained models' errors cross the damaged/undamaged line.

## Who did what

| Part | Folder | Author |
|---|---|---|
| A. Data pipeline (download, building crops, splits, PyTorch loader) and the zero-shot VLM | [`nancy_part_a/`](nancy_part_a/) | Nancy Hu |
| B. Siamese CNN, including the wildfire-held-out run | [`kyle_part_b/`](kyle_part_b/) | Kyle Bender |
| C. DINOv2 model, including the four held-out runs | [`part_c_dinov2/`](part_c_dinov2/) | Qian Tang |
| D. Shared evaluation code, scoring for all four experiments, error analysis and the demo | [`georgia_part_d/`](georgia_part_d/) | Georgia Dawahare |

The report was written together. This repository is a cleaned copy of the team's GitLab repository, published by Georgia with her teammates' permission. The original commit history is not included.

## My part (Georgia)

Everything in `georgia_part_d/`:

- `experiments/e1_compare.py`: per-class and macro-F1 for each model, paired model comparison, and where two models agree or share errors.
- `experiments/e2_heldout.py`, `e2_gap_ci.py`: leave-one-disaster-type-out scoring. It compares the held-out model with the standard model on exactly the same buildings, so the only difference is what the model was trained on.
- `experiments/e3_selective.py`: selective prediction. Ranks buildings by confidence, reports accuracy on the kept set at each review rate, and computes the area under the risk-coverage curve.
- `experiments/e4_two_class.py`: collapses four-class predictions to damaged/undamaged and splits errors into boundary and severity errors.
- `experiments/bootstrap.py`: the scene-level bootstrap behind every confidence interval. Buildings in the same scene are not independent, so the bootstrap resamples whole scenes.
- `tests/check_*.py`: a check script for each experiment, run on small hand-made inputs whose answers were worked out by hand. We also planted bugs on purpose to confirm the checks fail.
- `demo/`: a static web page that steps through one test scene per disaster type and shows labels, each model's predictions, its mistakes and the buildings it would send for review. `demo/app.py` is an earlier Gradio version.
- `results/`: the saved outputs of every experiment.

I built Part D with Claude Code as a coding agent; the report's appendix describes how I directed and checked it.

## Running the scoring code

The scripts read the team's building table (`buildings_slim.parquet`, produced by Part A) and prediction CSVs in the team format (`building_id, label, pred_label, p_no_damage, p_minor, p_major, p_destroyed, disaster, peril_type`). Each script's docstring has a full example, for instance:

```bash
python georgia_part_d/experiments/e2_heldout.py \
  --table /path/to/xbd/buildings_slim.parquet \
  --standard predictions/standard.csv \
  --heldout wildfire=predictions/heldout_wildfire.csv \
  --out results/e2.csv
```

The check scripts need only NumPy, pandas and pyarrow:

```bash
for t in georgia_part_d/tests/check_e*.py; do python "$t"; done
```

## What is not included

- **xBD imagery and labels.** xBD is distributed under CC BY-NC-SA 4.0 (non-commercial, share-alike, attribution required). Download it from the [xView2 site](https://xview2.org/) under those terms. `nancy_part_a/` builds the crops and tables from the raw download, and `georgia_part_d/demo/fetch_scenes.py` fetches the few test scenes the demo shows.
- **Per-building prediction files and model weights.** They are large and contain xBD labels. The aggregate results in `georgia_part_d/results/` and `georgia_part_d/DINOv2_E2/results/` are included.
- **Cluster paths.** The original scripts ran on NYU's HPC cluster; personal paths are replaced with `/scratch/<netid>/`.

## Acknowledgements

Thanks to Professor Saining Xie and the CSCI-GA 2271 course staff, and to NYU High Performance Computing for compute. xBD: Gupta et al., *xBD: A Dataset for Assessing Building Damage from Satellite Imagery*, CVPR Workshops 2019.

The satellite imagery in `report/figures/` (`fig_errors.png`, `fig_data.pdf`) is adapted from xBD (Gupta et al., 2019; imagery from the Maxar Open Data Program) and, like xBD, is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
