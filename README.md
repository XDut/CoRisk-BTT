# CoRisk-BTT

Code and aggregate results accompanying the manuscript *"CoRisk-BTT: Coexistence-Adaptive Risk-Controlled Machine Learning for Beta-Thalassemia Trait Screening"* (Aryan Dutta).

**Research prototype only; not for clinical use.** The four-state coexistence-aware method is evaluated on synthetic complete blood count (CBC) data. The public clinical screening dataset has no iron-deficiency reference labels, so it supports only a binary carrier-risk calibration experiment. This is a retrospective analysis of recorded diagnoses, not clinical validation of the full algorithm.

## Contents

| File / folder | Purpose |
|---|---|
| `core.py` | Coexistence-weighted score, order-statistic rank threshold, subgroup calibration for four-state probabilities and labels, and a synthetic demo (`python core.py`) |
| `experiment.py` | Synthetic four-state experiments (writes `results/`) |
| `clinical.py` | Binary calibration experiment on the public HPLC/CBC dataset (CBC-only, six predictors) |
| `test_core.py` | Unit tests for `core.py` |
| `CoRisk_BTT_figure_source.py` | Regenerates manuscript Figures 1-3 from reported values (no patient data). Running it creates `Fig1`, `Fig2` and `Fig3` as separate `.eps`, `.pdf` and `.png` files (9 files) next to the script; the figure files are not stored in this repository |
| `LICENSE` | MIT License |
| `results/` | Archived synthetic outputs; `results/clinical/` holds aggregate clinical-split outputs |
| `tests.log`, `clinical_run.log` | Logs from the archived runs |

## Installation

Results were produced with Python 3.13.5 and the exact package versions in `requirements.txt` (also recorded in `results/clinical/metadata.json`).

```sh
python -m pip install -r requirements.txt
```

Use the pinned versions: the synthetic results reproduce to floating-point precision with them, but newer scikit-learn/xgboost releases change the numbers.

## Reproduce

```sh
# 1. Unit tests
python -m unittest -v test_core.py

# 2. Synthetic experiments -> results/
python experiment.py --out results

# 3. Clinical binary-calibration experiment -> results/clinical/
python clinical.py --csv '/path/to/HPLC data_4129.csv' --out results/clinical

# 4. Optional: standalone prototype demo (simulated probabilities)
python core.py

# 5. Optional: generate the manuscript figures. Writes Fig1/Fig2/Fig3 as
#    separate .eps, .pdf and .png files next to the script (requires matplotlib)
python CoRisk_BTT_figure_source.py
```

## Clinical data (not included)

No patient-level records or trained clinical models are distributed here. Obtain the dataset yourself from its source, subject to its own terms:

https://www.kaggle.com/datasets/abhraghoshcmc/hplc-based-thalassemia-screening-data

The analysed file was `HPLC data_4129.csv` (13,031 records; 12,967 eligible after restricting to five diagnosis categories). Check your copy against the SHA-256 in `results/clinical/metadata.json`. Do not commit the CSV to this repository.

## What the clinical script does

`clinical.py` uses only six CBC inputs (RBC, HB, MCV, MCH, MCHC, RDWcv). It normalizes diagnosis whitespace, restricts to five explicit diagnosis categories, groups exact duplicate CBC vectors, runs five overlapping 50/30/20 train/calibration/test splits (seeds 2026-2030), compares matched-risk baselines, and runs a separate quality-sensitivity split. There is no confirmed unique patient identifier, so the grouped split cannot guarantee unique patients. The 5% false-negative risk and 95% confidence targets are exploratory design choices, not clinical recommendations, and the guarantees are conditional on stated assumptions. The MCV-subgroup audit deliberately shows the fallback when calibration support is insufficient; MCV is not used as an iron-deficiency diagnosis.

## Output files

- `results/clinical/metrics.csv`: per-split test metrics, thresholds, counts, nominal binomial intervals, subgroup summaries
- `results/clinical/splits.csv`: split sizes and carrier counts
- `results/clinical/summary.csv`: descriptive variability across overlapping splits
- `results/clinical/metadata.json`: input-file SHA-256, schema counts, software versions
- `results/*.csv`, `results/metadata.json`: synthetic experiment outputs

## License

Code is released under the MIT License; see `LICENSE`. The clinical dataset is not part of this repository and remains under its own licence (CC BY-SA 4.0, see its Kaggle page).
