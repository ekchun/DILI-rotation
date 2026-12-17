# CLAUDE.md — DILI-rotation

Guidance for future sessions (human or Claude) working in this repo.

**The repo contains many near-duplicate CSVs, models and prediction files, most of them
superseded.** This file names the ones the current results actually use. If a path is not
listed under "Canonical files" below, assume it is exploratory or superseded and do not
use it for results without checking first.

Branch at time of writing: `ec_transporter_code`.

---

## 1. What the results are built from

Three families of model feed the paper:

| Family | What it is | Count |
|---|---|---|
| **Readout models** | One model per assay endpoint, predicting that assay from structure | 10 |
| **DILI models, experimental** | DILI predicted from *measured* assay values (+ optional MOE descriptors) | 8 |
| **DILI models, imputed** | DILI predicted from *model-imputed* assay values (+ optional MOE descriptors) | 7 |

All DILI models are scored on the **same 435 held-out compounds**, which is what makes the
experimental-vs-imputed comparison valid.

---

## 2. Canonical files

### 2.1 Evaluation set and ground truth

```
to_predict/435_with_moe_descriptors.csv
```

435 compounds. **244 DILI-positive, 191 DILI-negative** (prevalence 0.561).

- `DILIst_Classification` — **true experimental labels**. This is valid ground truth for scoring.
- `BSEP, CellCount, GSH, MitoStruct, MMP, MRP3, MRP4, NucArea, NucMask, ROS` — these ten
  readout columns are **model-imputed, not measured**. These compounds have no experimental
  readouts; that is what "no-experimental set" means.
- Disjoint from every training set (verified: zero compound-id overlap with the measured
  datasets).

> `datasets/to_predict/435_with_moe_descriptors.csv` is a **byte-identical copy**
> (same md5). Either works; prefer the `to_predict/` one for consistency.

### 2.2 Performance metrics for every model

```
best_models/dili_model_performance.csv
```

One row per model per subset. **This file is correct** — every value was checked against
each model's own `model_metrics.json` and against metrics recomputed from the prediction
CSVs (max deviation 5e-10). Use it rather than re-deriving metrics.

Caveats:
- Headers and string values are **space-padded** (`'features            '`). Read with
  `skipinitialspace=True` and strip both column names and string values. Under pandas 3,
  `df[c].dtype == object` is False for string columns — use
  `pd.api.types.is_string_dtype` or `select_dtypes` instead.
- `bal_accuracy` is **not** present in the model JSONs (it is `None` there); it was computed
  downstream. It is nonetheless correct — confirmed by recomputation from the predictions.
- `roc_auc` / `prc_auc` **cannot** be recomputed from the prediction CSVs, which store hard
  0/1 calls only. Re-running the models is required for ROC/PR curves.

### 2.3 Readout models (10)

Directory `best_models/<READOUT>/`, each with `*_model_metadata.json`,
`*_model_metrics.json` and the model tarball:

| Readout | Model file |
|---|---|
| BSEP | `BSEP/BSEP_transporters_pIC50_add_valid_model_3db82b47-ee82-4c36-b458-118c980d3d1f.tar.gz` |
| MRP3 | `MRP3/MRP3_transporters_pIC50_add_valid_model_19a5c575-d78b-4907-b9c9-297d88e96c49.tar.gz` |
| MRP4 | `MRP4/MRP4_transporters_pIC50_add_valid_model_46f80805-46a0-4c68-acdb-87da6482f693.tar.gz` |
| MMP | `MMP/MMPclean_model_df0ab90b-9f7f-4333-bf0b-2a873b83137b.tar.gz` |
| CellCount | `CellCount/CellCount_model_7056503e-a55a-4873-b71c-3f457337deb0.tar.gz` |
| GSH | `GSH/GSH_MT_model_23fafe36-fd60-42dd-8ec1-96cd63680b15.tar.gz` |
| MitoStruct | `MitoStruct/MitoStruct_MT_model_1db51848-c33a-4056-9832-e6be2ed36f2c.tar.gz` |
| NucArea | `NucArea/NucArea_MT_model_5092d2ea-1cbf-4713-9d8a-ee01a2a00951.tar.gz` |
| NucMask | `NucMask/NucMask_MT_model_3c051561-0631-4dd7-9f47-dff743e50ff6.tar.gz` |
| ROS | `ROS/ROS_cell_health_MT_model_38dbeec5-962c-4f0e-819a-767a7a03a433.gz` |

Readout predictions on the 435 set: `predictions/<READOUT>_predictions.csv` (10 files).

**ROS is irregular**: its archive ends `.gz`, not `.tar.gz` (it is still a gzipped tar), and
its JSONs carry timestamp suffixes with a space in the name —
`ROS_model_metadata.json 17-28-12-817.json`, `ROS_model_metrics.json 17-28-12-810.json`.
Quote these paths.

**Several readout models are multitask.** GSH, MitoStruct, NucMask and ROS are each one
7-task cell-health model; MRP4 is a 3-task transporter model (MRP3 + MRP4 + BSEP). See
§4.3 for how to read their metrics correctly.

### 2.4 DILI models — imputed readouts (7) ← the main result

```
best_models/DILI_imp/retrain/
```

| Feature set | Model file | Predictions |
|---|---|---|
| ch | `ch_DILIst_final_model_39ddb787-…c42c.tar.gz` | `predictions/ch_DILIst_final.csv` |
| ch + txptr | `ch_txptr_DILIst_final_model_c4778907-…e49b0.tar.gz` | `predictions/ch_txptr_DILIst_final.csv` |
| moe | `moe_DILIst_final_model_3a9ab656-…11033.tar.gz` | `predictions/moe_DILIst_final.csv` |
| moe + ch | `moe_ch_DILIst_final_model_c4f15a9d-…9df68.tar.gz` | `predictions/moe_ch_DILIst_final.csv` |
| moe + ch + txptr | `moe_ch_txptr_DILIst_final_model_f144402c-…24eb.tar.gz` | `predictions/moe_ch_txptr_DILIst_final.csv` |
| moe + txptr | `moe_txptr_DILIst_final_model_c38e03d5-…d406.tar.gz` | `predictions/moe_txptr_DILIst_final.csv` |
| txptr | `txptr_DILIst_final_model_ffd0d2e4-…a675.tar.gz` | `predictions/txptr_DILIst_final.csv` |

Development set 756 compounds, scaffold split with 5-fold CV; the 435 compounds are this
family's own `test` subset (756 + 435 = 1191).

### 2.5 DILI models — experimental readouts (8)

Model tarballs sit at the top of `best_models/DILI_exp/`; metadata and metrics are in
`best_models/DILI_exp/info/`.

| Feature set | Model file (`best_models/DILI_exp/`) | Predictions (`predictions/retrain/`) |
|---|---|---|
| bsep | `DILIst_meas_bsep_model_8121ed49-…a637.tar.gz` | `DILI_bsep_exp_predictions.csv` |
| ch | `DILIst_meas_ch_model_ab1947f3-…ef177.tar.gz` | `DILI_ch_exp_predictions.csv` |
| ch + txptr | `DILIst_meas_all10_model_9a8cd3ac-…b049.tar.gz` | `DILI_all10_exp_predictions.csv` |
| txptr | `DILIst_meas_txptr_model_bf11f624-…6e.tar.gz` | `DILI_txptr_exp_predictions.csv` |
| moe + bsep | `moe_DILIst_meas_bsep_model_8fc75eb3-…ad89.tar.gz` | `DILI__bsep_chem_exp_predictions.csv` |
| moe + ch | `moe_DILIst_meas_ch_model_e25c8f7a-…c685.tar.gz` | `DILI_chem_ch_exp_predictions.csv` |
| moe + ch + txptr | `moe_DILIst_meas_all10_model_8d0d1cec-…c31d.tar.gz` | `DILI_moe_all_exp_predictions.csv` |
| moe + txptr | `moe_DILIst_meas_txptr_model_437b6966-…023d.tar.gz` | `DILI_chem_txptr_exp_predictions.csv` |

This mapping was **verified by recomputing each file's metrics and matching them to the
performance CSV** — do not infer it from the filenames alone (see §4.1).

Training data: `datasets/measured/DILIst_meas_*.csv`. Development sets range from 119 to
371 compounds and each model's own scaffold test set holds only 22 to 66 compounds, which
is why all cross-model comparison uses the 435 set instead.

> `best_models/DILI_exp/measured/DILIst_meas_*.csv` are **identical copies** of
> `datasets/measured/DILIst_meas_*.csv` (verified by md5).

---

## 3. Naming decoder

| Token | Means |
|---|---|
| `ch` | the 7 cell-health readouts (CellCount, GSH, MitoStruct, MMP, NucArea, NucMask, ROS) |
| `txptr` | the 3 transporters (BSEP, MRP3, MRP4) |
| `all10` | all ten assays, i.e. `ch + txptr` |
| `moe` | MOE chemical descriptors |
| `chem` | **also MOE descriptors** — `chem` and `moe` are used interchangeably in filenames |
| `meas` | trained on measured assay values |
| `imp` / `_DILIst_final` | trained on imputed assay values |
| `MT` | multitask model |
| `_local` | a locally repacked copy of the same model (see §4.2) |

---

## 4. Traps

### 4.1 `predictions/retrain/` holds the EXPERIMENTAL models

This is the single most confusing thing in the repo.

- `predictions/retrain/*_exp_predictions.csv` (8 files) → **experimental**-readout DILI models
- `predictions/*_DILIst_final.csv` (7 files, repo-level `predictions/`) → **imputed**-readout DILI models

The word "retrain" appears in both `predictions/retrain/` (experimental) and
`best_models/DILI_imp/retrain/` (imputed) and means different things in each.

Filenames are also not a reliable guide to feature set: `DILI_all10_exp_predictions.csv`
is the `ch + txptr` model, `DILI_moe_all_exp_predictions.csv` is `moe + ch + txptr`, and
`DILI__bsep_chem_exp_predictions.csv` has a double underscore. Use the table in §2.5.

### 4.2 `_local.tar.gz` vs `.tar.gz`

Many model directories hold both. They contain the same members
(`model_metadata.json`, `model_metrics.json`, `transformers.pkl`, `best_model/`); the
`_local` copy differs only by an extra `./` entry and a few bytes, i.e. it was repacked
locally. **Either can be loaded.** Prefer the plain `.tar.gz`.

### 4.3 Multitask metrics are task-averaged at the top level

In a multitask model's `model_metrics.json`, the top-level `prediction_results` values
(`roc_auc_score`, `bal_accuracy`, …) are **averaged across all tasks** and are *not* the
metric for the readout named in the folder. The per-task values are in the parallel arrays
`task_roc_auc_scores`, `task_bal_accuracies`, `task_prc_auc_scores`, `task_matthews_ccs`,
indexed by position in `training_dataset.response_cols`.

Worked example — the ROS model's top-level ROC-AUC is 0.785, but the ROS task value is
0.903 (`response_cols` index 3). `best_models/dili_model_performance.csv` already holds
the correct per-task values.

Also: `confusion_matrix` is a list of per-task 2x2 matrices for multitask models and a
single 2x2 for single-task models — normalise on `ndim` before indexing.

Per-task `n` is smaller than the split size wherever compounds lack that assay. For the
transporters the split is 137 compounds but the scored n is BSEP 124, MRP4 86, MRP3 82.

### 4.4 MMP's task name differs

In the MMP model the response column is `active`, but it appears as `active_MMP` in
`best_models/dili_model_performance.csv`. Every other readout uses the same name in both.

### 4.5 Prediction CSVs hold hard calls only

Columns are `compound_id, base_rdkit_smiles, DILIst_Classification_pred` — 0/1 only, no
probabilities. Confusion matrices and threshold metrics can be recomputed from these;
ROC and PR curves cannot.

### 4.6 Superseded directories — do not use for results

| Path | What it is |
|---|---|
| `predictions/old/` | 24 earlier prediction CSVs, superseded |
| `best_models/DILI_imp/solo/` | earlier single-feature-set DILI models |
| `best_models/DILI_imp/chem_combos/` | earlier chemistry-combination DILI models |
| `best_models/DILI_exp/not_best/` | the `all9` and `ch6` variants, not selected |
| `AMPL_models/OLD/` | ~1,300 files of earlier model dumps |
| `datasets/to_predict/OLDimputed_test_with_moe_descriptors.csv` | superseded |

### 4.7 Known upstream issue affecting metrics

For RF and XGBoost k-fold runs in AMPL, `best_test_*` was computed as a fold-ensemble
average rather than from the retrained production model. `best_valid_*` was always
trustworthy. A fix exists on the `ekc-kfoldcv` branch. If you encounter a results file
produced before that fix, prefer `best_valid_*`.

---

## 5. Splits

- All DILI and transporter models: **scaffold** split, `split_strategy: k_fold_cv`,
  `num_folds: 5`, `split_test_frac: 0.15`.
- Cell-health readout models: **multitask scaffold** split.
- AMPL reports the full development (train + validation) pool as `n_compounds` on *both*
  the `train` and `valid` rows, because CV metrics are pooled across folds. It is not a
  per-fold count. Development pool + test = full dataset (e.g. BSEP measured: 371 + 66 = 437).
- Split files live beside their datasets as `*_5_fold_cv_scaffold_<uuid>.csv` with columns
  `cmpd_id, subset, fold`, where `subset` is `train_valid` or `test`.

---

## 6. Hyperparameter search

200 trials per search. Scaffold split with 5-fold CV on a pre-computed split, pre-computed
features, `weight_transform_type: balancing`, uncertainty off for classification.

Note that `search_type` is set to `hyperopt` but the code path reached is **Optuna**
(`build_optuna_suggest`, logger `optuna_search`). Cite Optuna, not Hyperopt.

`loguniform` bounds in AMPL configs are given in **natural log** — e.g.
`loguniform|-6.907755,-4.60517` is 0.001 to 0.01. `ls`/`dp` use
`method|num_layers|range`, so `uniformint|2|16,256` means two hidden layers each sized
16–256.

---

## 7. Outputs produced for the paper

```
Claude outputs/figures/dili_calls_experimental.png      compound-level call heatmap, experimental models
Claude outputs/figures/dili_calls_imputed.png           compound-level call heatmap, imputed models
Claude outputs/figures/dili_test_results_biology.png     ch / txptr / ch + txptr on the 435 set, ROC-AUC and PR-AUC
Claude outputs/figures/dili_test_results_moe.png         moe feature sets on the 435 set, ROC-AUC and PR-AUC
Claude outputs/figures/dili_prauc_enrichment.png         PR-AUC as fold-enrichment over prevalence
Claude outputs/figures/upstream_readout_models.png       the 10 readout models, validation metrics
Claude outputs/code/dili_call_heatmaps.py / .ipynb       builds the two heatmaps
Claude outputs/code/dili_test_result_bars.py / .ipynb    builds the three 435-set bar figures
Claude outputs/code/upstream_readout_models.py / .ipynb  builds the readout-model figure
```

Every script regenerates its figures from the repo's own files and prints the numbers
behind them. Each expects to stay in `Claude outputs/code/` (it locates the repo from its
own path). `dili_test_result_bars.py` and `upstream_readout_models.py` take their metrics
from `best_models/dili_model_performance.csv`, so those figures cannot drift from the tables.

**`upstream_readout_models.png` reports the `valid` subset, not `test`** — the more stable
choice given the cell-health test sets hold only 27 compounds. Table 1 reports `test`, so
the two differ (MRP3 is 0.865 in the figure and 0.693 in the table). Say which subset you
mean wherever both appear. That figure also marks each readout's **own** PR-AUC baseline,
because prevalence ranges from 0.092 (MRP3) to 0.325 (BSEP) and a single 0.5 line misreads
every PR-AUC bar: measured against its own baseline, MRP3 is the strongest readout model
(5.6×) and BSEP only sixth (2.4×).

---

## 8. Environment

- Local (Apple Silicon): `.venv-mchip`, set up with `make sync-mchip` (not `sync-cpu`), which
  brings `tensorflow-macos` + `tensorflow-metal`.
- Disable the GPU with `tf.config.set_visible_devices([], 'GPU')` as the **first cell**,
  before any AMPL import, to avoid Metal kernel errors.
- HPC (CoreHPC): `.venv-cuda`, kernel registered as `atomsci-cuda`.
- Install inside the activated venv (`%pip` or `uv pip install`), never bare `pip`.

---

## 9. Working notes for future sessions

- **Verify before using.** The performance CSV, the experimental prediction-file mapping,
  and the identity of the 435 compound set across all 15 DILI models have each been checked
  against primary sources. Anything not listed in §2 has not been.
- **Ask which file is meant** when a request names a dataset loosely — this repo has several
  files with the same base name in different directories, and some are superseded.
- **Don't write into the repo without asking**, and keep generated figures, tables and code
  under `Claude outputs/`.
