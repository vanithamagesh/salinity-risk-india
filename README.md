# Monte Carlo risk mapping of groundwater salinity across India and its coastal belt

Code, data and results for the manuscript *Monte Carlo Risk Mapping Of Groundwater Salinity Across India And Its Coastal Belt Using National Monitoring Well Records* (V. Vanitha, Sri Ramachandra Institute of Higher Education and Research, Chennai).

The study uses 71,555 groundwater quality records from 33,455 monitoring wells of the Central Ground Water Board (CGWB) for 2019–2024. It predicts the probability that electrical conductivity (EC) exceeds 3000 µS/cm from predictors that need no measurement at the target well: location, distance to the sea, elevation, annual rainfall and the salinity of the nearest sampled wells. Classifiers are compared by Monte Carlo cross-validation with wells held out as whole units, gradient boosting is calibrated by isotonic regression, and a Monte Carlo simulation (20 bootstrap models × 100 rainfall draws) gives every coastal well a mean risk and a 5th–95th percentile range.

## Main results

| Quantity | Value |
|---|---|
| Cross-validation by well, gradient boosting | AUC 0.913 (0.903–0.925), ECE 0.008 |
| Forward test on the 2024 pre-monsoon round, one result per well | AUC 0.935; top 10% of wells hold 67.1% of saline wells |
| Spatial block test with a 25 km buffer | AUC 0.864 |
| Coastal belt (within 100 km of the sea) | 7,892 wells: 170 high risk, 1,735 moderate risk |
| Moderate-risk and high-risk wells with no saline record | 1,177 |
| Expected saline results among the 789 highest-risk wells | 312 (simulated 95% range 260–355) |

## Repository layout

```
code/
  1_salinity_risk_mc_v2.py        data preparation, predictors, Monte Carlo cross-validation, risk simulation
  2_salinity_extras_v2.py         capture curves, calibration groups, comparison with the previous record
  3_salinity_mc_draws_v1.py       re-runs the risk simulation with the same seed and keeps all 2,000 draws;
                                  convergence, variance split, Monte Carlo standard errors, predictor importance
  4_salinity_validation_v1.py     forward test on 2024, spatial blocks with buffers, rainfall direction, well matching
  notebooks/                      the same four steps as Colab notebooks (.ipynb)
figures/
  figstyle.py                     shared paths, style and map helpers
  fig01_ ... fig12_*.py           one script per manuscript figure; output goes to figures/output/
data/
  CGWB_wells_India_2019_2024_v1.csv   cleaned CGWB records (input of step 1)
  ne_10m_land.geojson                 Natural Earth 1:10m land polygons (public domain), used for maps
results/
  core/          cross-validation metrics and summaries, capture curve, calibration groups, risk of every coastal well
  monte_carlo/   convergence, variance split, importance, draws by rainfall year, surface sensitivity,
                 draws/draws_model_01..20.npy (100 draws × 7,892 coastal wells each, float32)
  validation/    forward test (scores, curves, predictions), spatial test, rainfall direction, well matching
  figures/       the twelve manuscript figures (600 dpi PNG)
```

## Running the analysis

The four steps were run on Google Colab (CPU runtime). Each step writes to the Google Drive folder `MyDrive/salinity_risk_v2`, or to a local folder `salinity_risk_v2_out` outside Colab, and skips work that is already saved, so a disconnected run can be resumed by running all cells again.

1. Copy `data/CGWB_wells_India_2019_2024_v1.csv` into the Colab session or into `MyDrive/salinity_risk_v2`.
2. Run `1_salinity_risk_mc_v2.py`. It downloads elevation (terrain tiles on the AWS Registry of Open Data) and annual rainfall for 1995–2024 (CHIRPS v2.0 through NOAA ERDDAP), then runs the cross-validation and the risk simulation.
3. Run `2_salinity_extras_v2.py`, then `3_salinity_mc_draws_v1.py`, then `4_salinity_validation_v1.py`.

Each script has a `QUICK_TEST` switch at the top for a short trial run. The random seed is 2026 throughout.

```
pip install -r requirements.txt
```

## Reproducing the figures

```
python figures/fig07_risk_map.py          # one figure
for f in figures/fig[0-9]*.py; do python "$f"; done   # all twelve
```

The scripts read only the files in `data/` and `results/`. Figure 10 interpolates the well risks onto a 0.025° grid and takes one to two minutes. The figures in `results/figures/` are the versions used in the manuscript; regenerated figures can differ slightly in font rendering where TeX Gyre Termes is not installed.

## Data sources

- Groundwater quality: Central Ground Water Board, Government of India, annual ground water quality tabulations, 2019–2024.
- Rainfall: Funk et al. (2015), CHIRPS v2.0 annual totals at 0.05°.
- Elevation: Mapzen terrain tiles, Registry of Open Data on AWS.
- Coastline and land: Natural Earth 1:10m land polygons.

## Notes

- `results/monte_carlo/draws/` holds about 63 MB of draws. GitHub accepts files up to 100 MB, so no extra setup is needed, but Git LFS can be used to keep the repository light.
- Wells are identified by coordinates rounded to three decimal places, because the tabulations carry no station identifier.
- The manuscript is under review. Please cite it once it is published.
