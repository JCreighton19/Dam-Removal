# Notebooks

Three folders, by when you use them. Every notebook finds the project root by
itself (the nearest folder above it with `etl/` and `config/`), so it runs from
any working directory. Notebooks that read the warehouse set `CASE_STUDY` in
their first code cell. They need the data on the cluster, except
`analysis/local_eda.ipynb`.

## Start here: interpreting the models

`statistical_model_interpretation.ipynb` is the presentation-oriented summary of the statistical modeling: the questions, the BA / BACI / distance / time models and their formulas in plain language, the key findings, robustness and limitations, and a summary for slides. Read-only: it loads the latest model outputs (`data/processed/mixed_model/<case_study>/`), checks they postdate the 8 Nov 2026 data corrections, and fits nothing. Run it on a compute node (data on the cluster).

## Typical order after a pipeline run

1. `qa/warehouse_qa.ipynb`
2. `qa/warehouse_integrity.ipynb`
3. `qa/preprocessing_audit.ipynb`
4. `qa/dar_sensitivity.ipynb`
5. `analysis/analysis_eda.ipynb`
6. `analysis/analysis_robustness.ipynb`
7. `analysis/model_input_eda.ipynb`
8. `sbatch data/slurm/fit_mixed_model.slurm`, then `analysis/mixed_model_results.ipynb`
9. `data/slurm/fit_distance_models.slurm` and `fit_stage4.slurm`, then
   `analysis/distance_model_results.ipynb`
10. `RUNS="audit_10km audit_30km"`, then `RUNS="time time_ml time_pretrend"` and
    `RUNS="modifiers modifiers_unadjusted"` (and the sensitivity checks
    `RUNS="time_ml_slopes time_coarse"`) with `fit_distance_models.slurm`, then
    `analysis/time_and_modifier_results.ipynb`
11. Predictive feasibility (after the model freeze): `STAGE=audit`, then `STAGE=targets`, then `STAGE=cv` with
    `data/slurm/predictive_feasibility.slurm`, reviewing `analysis/predictive_feasibility.ipynb` after each

## `qa/`: check the warehouse before analysis

| Notebook | What it's for | Run after |
|---|---|---|
| `warehouse_qa.ipynb` | Core and cleaned tables: files and row counts, key integrity (every count should be 0), dams / stations / links, map, `wq_measurement` parameters, censoring and units | `load_core_tables`, `clean_wq_results` |
| `warehouse_integrity.ipynb` | Stale derived tables, future-dated samples, what the link distance limits keep, raw-to-cleaned retention before vs after removal | the whole chain, through `build_analysis_dataset` |
| `preprocessing_audit.ipynb` | Read-only audit of `analysis_measurement`: duplicates, misplaced stations, outliers, competing removals, uneven sampling; writes flag tables to `data/processed/preprocessing_audit/<case_study>/`. Needs about 32 GB: run it on a compute node with `jupyter nbconvert --to html --execute --ExecutePreprocessor.timeout=-1` | `build_analysis_dataset` |
| `dam_funnel.ipynb` | Where listed removals drop out before the analysis table and why (match status, missing records, before- or after-only data), the payoff of accepting ambiguous dam matches, and looser eligibility rules. Diagnostic only | `AUDIT=funnel sbatch data/slurm/stage1_audits.slurm` |
| `conductance_plausibility.ipynb` | Checks for specific-conductance unit errors (implausibly low values, ≥ 100× jumps in a station's yearly median) and whether any reach the analysis tables; decided whether a cleaning rule was needed | `clean_wq_results`, `build_analysis_dataset` |
| `reservoir_station_audit.ipynb` | Feasibility check for a former-reservoir analysis: which upstream stations sat in the former reservoir (three independent signals), their eligibility and data, and the effect on BACI controls. The analysis was not pursued. Reads NHDPlus attributes, so run it on a compute node | `build_analysis_dataset` (both variants), `build_dam_reservoir` |
| `dar_sensitivity.ipynb` | What limiting links by drainage-area ratio and distance would keep. Its conclusion holds within 10 km; at 30 km the ratio rises with distance | `preprocessing_audit` (reads its `pair_features.parquet`) |

## `analysis/`: results

| Notebook | What it's for | Run after |
|---|---|---|
| `analysis_eda.ipynb` | Explores `analysis_measurement` before modeling: coverage, pre/post balance, value distributions, pooled before/after comparisons | `build_analysis_dataset` |
| `analysis_robustness.ipynb` | Before/after with one exposure per measurement, dam-level averages, a matched upstream control, measurement-consistency checks, by-dam event study | `build_analysis_dataset` |
| `model_input_eda.ipynb` | EDA on the exact rows the models use (fits nothing): exclusions, sample sizes, a map of the model dams, pre/post balance, outliers, a model-free BACI check, and the characteristics of the model dams and stations. `DAM_REMOVAL_ANALYSIS_INPUT` reads another file | `build_analysis_dataset` |
| `mixed_model_results.ipynb` | Reads the outputs of `analysis/mixed_model.py` (fits nothing itself, opens in seconds); section 7 compares them with the eligibility sensitivity runs (3 samples / 1 year) | `fit_mixed_model` |
| `distance_model_results.ipynb` | How each effect changes with distance downstream and reservoir size, with sensitivity and influence checks and minimum detectable effects; section 11 is the pre-specified eligibility sensitivity analysis. Fits nothing | `fit_distance_models` (RE=auto and RE=intercepts), `fit_stage4` |
| `time_and_modifier_results.ipynb` | How the BACI effect changes with years since removal (with a pre-trend check) and which dam and watershed characteristics go with larger or smaller effects (q-value screen); section 13 repeats the time models under the eligibility sensitivity rule. Fits nothing | `fit_distance_models.slurm` stage5 runs |
| `presentation_figures.ipynb` | Slide-ready figures of the main results, saved as PNGs to `data/processed/presentation_figures/<case_study>/`. Fits nothing | `fit_mixed_model`, `fit_distance_models` (primary) |
| `predictive_feasibility.ipynb` | Can pre-removal dam traits predict each dam's water-quality change (`docs/predictive_feasibility_prespec.md`)? The data audit, the per-dam targets and (section 9) the cross-validated go / no-go result. Fits nothing | `predictive_feasibility.slurm` (each stage) |
| `local_eda.ipynb` | Quick local EDA on the exported CSV (`analysis_measurement_all_removals.csv` at the repo root, from `data/slurm/export_analysis_csv.slurm`). Not in git (`.gitignore`) | `export_analysis_csv` |

## `exploration/`: early source exploration (historical)

Written while designing the pipeline, mostly on the pilot HUC8 19020401 or
`pilot_random5_seed42`. Several read outputs the pipeline no longer produces
(old `snapped_features_<huc8>.gpkg`, `dam_station_links_<huc8>.csv`), so they
may not rerun against the current data. Kept for reference.

| Notebook | Explores |
|---|---|
| `dams_exploration.ipynb` | The dam-removal list (Figshare, Mar 2026) |
| `wbd_exploration.ipynb` | Watershed boundaries (HUC8), and how the HUC4 / HUC8 lists were made |
| `stream_exploration.ipynb` | A sample NHDPlus HR stream dataset |
| `stream_network_exploration.ipynb` | The reach network from `build_stream_network` (diagnostics only) |
| `catchment_area_exploration.ipynb` | NHDPlus catchment areas |
| `wqs_station_exploration.ipynb` | Water-quality station metadata |
| `wqs_results_exploration.ipynb` | Downloaded WQP result records; the cleaning rules came from here |
| `pilot_network_analysis.ipynb` | How dams, stations, streams and watersheds relate spatially (pilot) |
| `link_table_analysis.ipynb` | The old `link_dams_stations` link table (pilot) |
| `relationship_map.html` | A saved interactive map from these explorations |
