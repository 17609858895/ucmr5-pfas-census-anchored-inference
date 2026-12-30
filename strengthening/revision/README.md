# Revision analyses

Scripts for the additional sensitivity analyses in Supporting Information Sections S17–S28. Install `requirements-revision.txt`, set `ANCHOR_WORKDIR` to a working directory with the inputs below, and run each script from the repository root, for example `python strengthening/revision/r04_estimation.py`. Tables are written to `results/revision` in that directory. `ANCHOR_JOBS` sets the number of worker processes (default: up to 8); lower it if memory is short. The results do not depend on it.

| Script | Analysis | Supporting Information | Output |
|---|---|---|---|
| `r01_spatial_cv.py`, then `r01b_spatial_summary.py` | Random, spatial-block, state and EPA-region validation; calibration | Section S18, Table S20, Fig. S6 | `r01_spatial_cv.csv` |
| `r02_learners.py` | Hyperparameter tuning and alternative learners | Section S19, Table S21 | `r02_learners.csv`, `r02_tuning.csv` |
| `r03_shap.py` | TreeSHAP values and partial dependence | Section S19, Fig. S7 | `r03_shap_importance.csv`, `r03_pdp.csv` |
| `r04_estimation.py` | Coefficient, selection, missing coordinates, balance, sample flow, EPA comparison | Sections S17, S20-S22, S24; Tables S18, S19, S22-S24, S26 | `r04a_lambda.csv` to `r04d_balance.csv` |
| `r05_other_pfas.py` | Other PFAS endpoints | Section S25, Table S27 | `r05_other_pfas.csv` |
| `r06_region_excluded_designs.py` | Design efficiency without regional labels | Section S26, Table S28 | `r06_region_excluded_designs.csv`, `r06_by_seed.csv` |
| `r07_depth_cost.py` | Completion fraction, visit cost and system weight | Section S27, Tables S29 and S30 | `r07_depth_cost.csv` |
| `r08_censoring.py` | Results below the reporting level | Section S23, Table S25 | `r08_censoring.csv` |
| `render_revision_figures.py` | Drawing of Figs. S6 and S7 | Figs. S6 and S7 | PNG and PDF |

Inputs in `ANCHOR_WORKDIR`:

- `data_derived/frame_systems.parquet`, `frame_features.parquet`, `small_frame_anchor.parquet` and `loc_event.parquet`, written by the scripts in `analysis`.
- `ext/external_cohort_v2_frozen.csv`, the Michigan and Washington cohorts written by `strengthening/external` (`r07` only).
- `spatial/spatial_predictions_frame.parquet`, the region-excluded predictions written by `strengthening/spatial` (`r07` only).

The reported tables are in `strengthening/reference_results/revision`. Figs. S6 and S7 can be redrawn from them without the inputs above: `python run_strengthening.py install-reference --workdir plots`, then `python run_strengthening.py figures-revision --workdir plots`. The results were produced with xgboost 3.2.0, catboost 1.2.10 and shap 0.52.0.
