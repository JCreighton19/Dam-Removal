# Dam Removal and Water Quality

DS5500 capstone project (Northeastern, team 4) studying how dam removals affect water quality upstream and downstream of the removed dam.

![Glines Canyon Dam on the Elwha River, Washington, partway through its removal in March 2012](docs/glines_canyon_dam_removal.jpg)

*Glines Canyon Dam on the Elwha River, Washington, during its removal (March 2012). Photo: Janis Burger, National Park Service, public domain ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Glines_canyon_dam_removal_crane_NPS_Photo_3-1-12_NPS_photo_J_Burger_(2)_(17139325269).jpg)).*

## Motivation

Dams store water, control floods and generate power, but they also slow and warm rivers, trap sediment and nutrients, and block migrating fish. More than 2,300 dams have been removed in the United States since 1912, and removals are increasingly used to restore rivers, from small mill dams to the four large Klamath River dams removed in 2023–2024.

Yet relatively few removals have been monitored well enough to evaluate, and published studies report water-quality responses that vary widely in direction and size. Decision-makers therefore lack general evidence about what to expect downstream when a dam comes out. This project asks:

1. How do water-quality measures such as water temperature, dissolved oxygen, pH and turbidity change after dam removal?
2. Which site characteristics (dam size, land cover, distance downstream) are associated with larger or smaller changes?
3. Can the response at a future removal site be predicted from those characteristics?

It answers them with national public data: every removal in the American Rivers database, linked along the river network to nearby Water Quality Portal monitoring stations. Across the removals with enough monitoring, the average downstream changes were small: slight cooling (−0.20 °C) and more dissolved oxygen (+0.20 mg/L) near the dam, fading with distance. Responses varied genuinely between dams, but the available site characteristics could not predict them.

## Approach

The pipeline places each dam removal and each water-quality monitoring station on the NHDPlus HR river network, links stations to the dams above and below them, downloads the measurements from the years around each removal, and builds a Parquet + DuckDB warehouse. Mixed-effects models (before/after and BACI designs) then estimate the change in each water-quality measure after removal, how it varies with distance downstream and time since removal, and which dam and watershed characteristics go with larger or smaller changes. The [Pipeline](#pipeline) section shows the full flow.

## Key results

- **Few removals were monitored well enough to study:** of 2,325 recorded removals, 306 had enough water-quality data before and after removal to model, and only 42 also had an upstream comparison station.
- **Average changes were small:** downstream water was slightly cooler (−0.20 °C) and held slightly more dissolved oxygen (+0.20 mg/L) after removal, both below the thresholds treated as meaningful (±0.5). Most other measures showed no meaningful change.
- **Effects were local:** the cooling was strongest right below the dam and gone by about 10 km downstream.
- **Results with upstream controls were mostly inconclusive,** because too few dams had them.
- **Site characteristics did not predict responses:** dams genuinely differ in how water quality responds, but dam size, land cover and region could not forecast it for a new site.
- **Takeaway:** better before-and-after monitoring, including upstream control stations, is needed to judge removals with confidence.

![How the dam removals narrow through the pipeline](docs/dam_funnel.png)

## Data sources

| Source | Used for |
|---|---|
| American Rivers dam removal list (Figshare, Mar 2026) | Dam locations and removal years |
| USGS Watershed Boundary Dataset (WBD) | HUC8 watershed boundaries |
| NHDPlus High Resolution | Stream flowlines, water bodies and the flow network |
| Water Quality Portal (WQP) | Monitoring stations and measurements |
| Annual NLCD, Collection 1.2 (MRLC) | Land cover of each station's upstream area |
| PRISM monthly grids | Precipitation and temperature over each station's upstream area |

## Repository layout

```
config/       Case-study configs and reviewed manual corrections
              (snap_overrides.csv, known_station_reaches.csv, suspect_dam_matches.csv)
etl/          One script per pipeline stage; shared rules and helpers in etl/common/
analysis/     Statistical models, reports, the Tableau export, and read-only audits (analysis/audits/)
data/slurm/   One Slurm job per stage; case_study.env selects the case study
docs/         Warehouse spec, pre-specifications, model freeze, review and re-run guides
notebooks/    QA, results and early exploration notebooks (see notebooks/README.md)
tests/        Unit tests (pytest, or python tests/<file>.py)
```

Data (`data/raw/`, `data/processed/`, `data/warehouse/`) is not tracked in git. It lives on the Explorer cluster at `/courses/DS5500.202710/teams/team4`. Generated case-study configs (`all_removals.yaml`, `pilot_random<n>_seed<seed>.yaml`) are created there by `sample_random_pilot`.

## Setup

On Explorer:

```bash
sbatch create_env.slurm                 # create or update the `dam-removal` conda env
sbatch data/slurm/run_tests.slurm       # run the tests (logs in data/slurm/logs/)
```

The case study is set in `data/slurm/case_study.env`, which every job reads: `PILOT_N_DAMS=all` runs every dam removal (`all_removals`); a number runs a random sample (`pilot_random<n>_seed<seed>`, with `PILOT_SEED`).

## Pipeline

![ETL pipeline](docs/pipeline_flowchart.svg)

Run the whole chain from the login node; each stage is a Slurm job that waits for the previous one to succeed:

```bash
bash data/slurm/run_pipeline.sh                          # every stage
bash data/slurm/run_pipeline.sh --from match_dams        # resume from a stage
bash data/slurm/run_pipeline.sh --list                   # list the stages
```

| Stages | What they do |
|---|---|
| `download_wqp_stations`, `select_candidate_stations` | WQP stations in the case study's HUC8s |
| `download_streams`, `unzip_nhdplus` | NHDPlus HR packages, kept as slim GeoPackages |
| `snap_features`, `link_dams` | Nearest-flowline snapping and links: the baseline the reach matching is compared with, and the `link_source: snapped` alternative |
| `station_candidates`, `select_station_reaches`, `match_dams`, `link_reaches` | Evidence-based reach matching for stations and dams, then dam–station links along the network (spec 3.13) |
| `download_wqp_results` | Measurements within each dam's analysis window |
| `load_core_tables`, `clean_wq_results`, `build_daily_measurements` | Core warehouse tables and the cleaned, daily measurements |
| `build_views`, `build_dam_reservoir` | DuckDB views (eligibility, exposure, station QC flags) and mapped reservoirs |
| `build_station_watershed` → `load_climate` | Upstream areas, land cover and climate for each station |
| `build_analysis_dataset` | The modeling table `analysis_measurement` |

Notes:

- **Job limit.** Long stages resume where they stopped and are submitted as several attempts (see the header of `run_pipeline.sh`); `parallel_huc8.sh` can split a queued per-HUC8 stage across side jobs.
- **Re-runs overwrite.** A submitted stage recomputes and replaces its outputs in place; back up first ([`docs/rerun_after_snapping.md`](docs/rerun_after_snapping.md)). Download stages only fetch what isn't already on disk.
- **Don't hold `warehouse.duckdb` open** while the chain runs: several stages write to it and DuckDB refuses the write. In notebooks, read the Parquet files or open the database inside a `with` block.
- **Manual review.** Dam locations and station reaches were checked by hand; corrections live in `config/snap_overrides.csv` ([`docs/dam_review.md`](docs/dam_review.md), [`docs/station_review.md`](docs/station_review.md)).

The warehouse tables, cleaning rules, matching rules and views are specified in [`docs/warehouse_spec.md`](docs/warehouse_spec.md).

## Analysis

| Step | Job | Code | Results |
|---|---|---|---|
| Before/after and BACI effects per measure | `fit_mixed_model.slurm` | `analysis/mixed_model.py` | `notebooks/analysis/mixed_model_results.ipynb` |
| Distance, reservoir size, time since removal, dam characteristics | `fit_distance_models.slurm`, `fit_stage4.slurm` | `analysis/distance_models.py`, `analysis/stage4_report.py` | `distance_model_results.ipynb`, `time_and_modifier_results.ipynb` |
| Predictive feasibility | `predictive_feasibility.slurm` | `analysis/predictive_feasibility.py` | `predictive_feasibility.ipynb` |
| Tableau export | `export_tableau.slurm` | `analysis/export_tableau.py` | `dam_removal_dashboard.twb` |

The run order and every notebook's purpose are in [`notebooks/README.md`](notebooks/README.md); `notebooks/statistical_model_interpretation.ipynb` summarizes the models and findings in plain language.

Key documents:

- [`docs/model_freeze.md`](docs/model_freeze.md): the frozen models, data and outputs, with a dated change log
- [`docs/practical_significance_thresholds.md`](docs/practical_significance_thresholds.md): the meaningful-change thresholds used to classify effects
- [`docs/time_and_modifier_models.md`](docs/time_and_modifier_models.md): the time-since-removal and characteristic models
- Pre-specifications, written before the corresponding results were seen: [eligibility sensitivity](docs/eligibility_sensitivity_prespec.md), [control sensitivity](docs/control_sensitivity_prespec.md), [predictive feasibility](docs/predictive_feasibility_prespec.md)

## Dashboards

Interactive Tableau dashboards: **[`dam_removal_packaged_dashboard.twbx`](dam_removal_packaged_dashboard.twbx)** (about 4 MB)

The packaged workbook includes all the data it needs. Download it and open it in Tableau Desktop or the free [Tableau Public desktop app](https://www.tableau.com/products/public/download). GitHub cannot display it in the browser; the screenshots below show each dashboard.

| Dashboard | Shows |
|---|---|
| Overview | Where the removals are, how much data the analysis uses, how site characteristics relate to the effects, and whether effects can be predicted for new regions |
| Water Quality Responses | The estimated change in each measure after removal, scaled to its meaningful-change threshold, and how it varies with distance downstream, with 95% confidence intervals |
| Dam Explorer | A modeled dam's monitoring stations and the observed water quality before and after its removal |

![Overview dashboard](docs/dashboard_overview.png)

![Water Quality Responses dashboard](docs/dashboard_water_quality_responses.png)

![Dam Explorer dashboard](docs/dashboard_dam_explorer.png)

The data come from public sources: the American Rivers Dam Removal Database ([doi:10.6084/m9.figshare.5234068](https://doi.org/10.6084/m9.figshare.5234068)), the Water Quality Portal, NHDPlus, Annual NLCD and PRISM. American Rivers allows use of its database provided it is cited.

For development, the unpackaged workbook (`dam_removal_dashboard.twb`) reads `tableau_data/` instead, which is not tracked in git; regenerate it with `sbatch data/slurm/export_tableau.slurm` and copy it to the repository root. On another machine Tableau will ask you to locate that folder the first time.
