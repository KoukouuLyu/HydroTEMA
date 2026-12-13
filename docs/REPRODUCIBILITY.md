# Reproducibility Guide

## 1. Verify reported paper summaries offline

Run the following command from the repository root with Python 3.10 or newer (standard library only, no external dependencies required):

```sh
python3 -I experiments/paper/reproduce.py --check
```

The script recomputes the headline statistics from [`experiments/paper/results/`](../experiments/paper/results/) and checks the study job manifest against [`expected_output.txt`](../experiments/paper/results/expected_output.txt), exiting with a nonzero status on any discrepancy.

| Manuscript table | Input file(s) | Verified statistics |
| --- | --- | --- |
| Tables 3–5 | `benchmark_scores.csv`, `target_basins.csv` | Six median metrics, NSE ≥ 0.50 coverage, and median test NSE by climate group |
| Table S8 | `flood_reductions.csv`, `flood_windows.csv` | Cross-basin medians of within-basin peak and 7-day volume APE reductions (2,837 events) |
| Tables S9–S11 | `experience_search_records.csv`, `subset_test.csv` | 15-minute validation NSE, test medians, lower quartiles, and NSE ≥ 0.50 coverage across pool sizes |
| Table S13 | `search_task_records.csv` | Median evaluated structures, LLM token usage, and token reduction versus single-agent search |

In the 20-basin subset files, the 100-source rows match the corresponding full HydroTEMA results from the 100-basin comparison. Missing entries in `subset_test.csv` correspond to ablation runs that did not yield an executable model.

## 2. Study design and protocol

The benchmark evaluates **HydroTEMA** against seven primary methods (**BOHB**, **Random search**, **Fixed GR4J–LSTM**, **Regional δHBV**, **dPL–XAJ**, **Tuned LSTM**, and **HBV**) on **CAMELS-US** using daily Daymet meteorological forcing (precipitation, maximum and minimum temperature, shortwave radiation, water vapour pressure, and Priestley–Taylor PET with coefficient 1.26) and observed daily streamflow:

- **Basin panels**: 100 source basins and 100 disjoint target basins stratified into four aridity/snow-fraction groups (25 targets per group; grouping thresholds: aridity = 0.8572, snow fraction = 0.0979). A fixed subset of 20 targets (5 per group) is used for experience-scale and ablation analyses. Read all gauge IDs as eight-character zero-padded strings.
- **Chronological split**:

| Period | Start date | End date |
| --- | --- | --- |
| Training | 1990-10-01 | 1997-09-30 |
| Validation | 1997-10-01 | 1999-09-30 |
| Test | 1999-10-01 | 2009-09-30 |

- **Compute budget and settings**: Automated graph-search and neural runs use a 7,200 s cumulative training-and-validation budget per basin, random seed `91611`, progressive training stages (5, 15, 45, and 135 epochs), `DeepSeek-V4.1-Flash-1017` for agent reasoning, and NVIDIA RTX 4090 GPUs (with conceptual HBV calibrated on CPUs).
- **Task manifest**: [`experiments/paper/configs/jobs.json`](../experiments/paper/configs/jobs.json) defines 200 study jobs (100 targets at 100 sources, plus 20 subset targets across 0, 20, 40, 60, and 80 sources). Filter `first_pool_size <= n` in [`source_basins.csv`](../experiments/paper/results/source_basins.csv) to recover each nested experience pool of size `n`.

## 3. Optional verification from daily runoff series

If you have a matching daily hydrograph archive (`runoff.npz`), install NumPy and run:

```sh
python experiments/paper/verify_daily.py data/runoff.npz
```

The script loads four NumPy arrays with pickling disabled:

| Key | Required contents |
| --- | --- |
| `basin` | 100 Unicode gauge IDs ordered as in `target_basins.csv` |
| `series` | `observed` followed by the eight method labels in `METHODS` ([`reproduce.py`](../experiments/paper/reproduce.py)) |
| `date` | 3,653 consecutive ISO dates from `1999-10-01` through `2009-09-30` |
| `runoff` | Finite daily discharge in mm d⁻¹ with shape `(100, 9, 3653)` |

Negative predictions are truncated to zero before recomputing NSE, KGE, NNSE, RMSE, MAE, and logNSE (with `epsilon_mm_day` equal to 1% of each basin's training-period mean observed discharge), together with peak and 7-day volume error reductions across all 2,837 flood events.

## 4. Preparing native CAMELS-US data

Follow the [installation instructions](../README.md#installation), then obtain the public [CAMELS-US time series](https://doi.org/10.5065/D6MW2F4D) and [CAMELS-US catchment attributes](https://doi.org/10.5065/D6G73C3Q).

Extract the time series under `data/raw/` (preserving `basin_mean_forcing/daymet/` and `usgs_streamflow/`) and place `camels_topo.txt`, `camels_soil.txt`, `camels_geol.txt`, and `camels_vege.txt` under `data/attributes/`, then build training datasets and 14-dimensional basin representations:

```sh
mkdir -p data
lists=experiments/paper/configs/basin_lists
awk 'NF {print $1}' "$lists/sources_100.txt" "$lists/targets_100.txt" > data/panel.txt
python scripts/analysis/has_first_wave/prepare_data.py \
  --raw data/raw --basins data/panel.txt --output data/training
python scripts/analysis/has_first_wave/prepare_features.py \
  --inputs data/attributes --data data/training --output data/features
```

Check `data/training/data_manifest.json` for missing files before fitting descriptors. Feature projection is fitted strictly on source basins without test-period discharge; [`representations.json`](../experiments/paper/configs/representations.json) provides the reference 14-dimensional vectors.

## 5. Dry-run job inspection

To inspect a configured study job locally without calling an LLM provider or GPU:

```sh
python scripts/revision_worker.py --job-id v11__HAS_zero__camels_07362587__seed91611
```

This dry-run prints the resolved job configuration (`prepared_only`, `training_started: false`).

## 6. Environment and release scope

Use [`pyproject.toml`](../pyproject.toml) for portable installation; [`frozen-requirements.txt`](frozen-requirements.txt) records the full reference dependency versions. Full end-to-end retraining requires locally downloaded CAMELS-US data, an LLM API credential, and GPU compute; this repository omits API keys, redistributed CAMELS-US time series, and trained model checkpoints.
