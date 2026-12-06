# battery-soh-digital-twin

Battery **state-of-health (SOH)** estimation and forecasting on real ageing data from the NASA PCoE Li-ion cells. The repo has three parts: (1) data-driven SOH estimation from charge/discharge health indicators (linear, gradient boosting, MLP); (2) a **PyBaMM** physics simulation of SEI-driven capacity fade for comparison; (3) a small **digital twin** that combines a physics prior with a data-driven correction and updates itself with a Kalman filter at each capacity check-up, then forecasts SOH and end of life.

> Starter scaffold prepared with AI assistance; experiments, extensions and write-up by Temitope Ologunbaba (in progress, Dec 2026).

## Why this matters

Batteries in EVs, grid storage and backup systems lose capacity with use. A battery management system (BMS) has to know the SOH to estimate range, keep the pack safe, plan warranty and maintenance, and decide on second-life use. Capacity cannot be measured directly in operation (a full test discharge is slow), so SOH is *estimated* from what the BMS can see: voltage, current and temperature during normal charging. Purely data-driven models need a lot of data and extrapolate badly. Physics models (single-particle and Doyle-Fuller-Newman models with degradation sub-models) generalise better but are hard to calibrate. **Hybrid, physics-informed "digital twins"** that combine the two are an active research topic (Severson et al., 2019; O'Kane et al., 2022).

## Data

The **NASA PCoE Battery Data Set** (B. Saha and K. Goebel, NASA Ames Prognostics Center of Excellence, 2007) contains cells **B0005, B0006, B0007 and B0018**. These are 2.0 Ah 18650 cells at 24 °C, charged CC 1.5 A to 4.2 V and then CV to 20 mA, and discharged at 2 A to 2.7, 2.5, 2.2 and 2.5 V. The tests stopped at 30 % fade, and there are 636 discharge cycles in total. NASA's original zip is no longer served, and the [data.nasa.gov page](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) currently lists no files. `battery/data.py` therefore downloads the unmodified `.mat` files (about 56 MB) from a widely used public mirror ([XiuzeZhou/RUL](https://github.com/XiuzeZhou/RUL)) and **checks their SHA-256 hashes**. NASA's own README is included with the download. No data is committed to this repo.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # includes pybamm (about 60 MB with casadi)
python run.py          # first run downloads the data; then about 20-60 s on a laptop CPU
python -m pytest -q
# or: make run / make test
```

Tested with Python 3.12 on macOS (Apple silicon). Delete `data/pybamm_fade.csv` to force a fresh PyBaMM simulation (200 cycles take about 5 s after compilation).

## What the baseline does

| file | content |
|---|---|
| `battery/data.py` | Downloads and verifies the data, then extracts 8 health indicators per cycle **without using the measured capacity**: CC and CV charge times, maximum charge temperature, the time for the discharge voltage to fall from 3.8 to 3.5 V, the voltage after 300 s and 1000 s, the initial IR drop, and the temperature rise over the first 600 s. Target: SOH = capacity / 2.0 Ah. |
| `battery/physics.py` | PyBaMM SPM with solvent-diffusion-limited SEI growth, using the built-in O'Kane 2022 (LG M50) parameter set, 1C cycling, and SEI rate x300 so fade is visible in 200 cycles. The simulated loss is fitted to `a*sqrt(n) + b*n` and used as a normalised **shape** prior `g(n)`. |
| `battery/twin.py` | `SOH(n) = s0 - a*g(n) - b*n/100`. The parameters `[s0, a, b]` are tracked by a Kalman filter, with a check-up every 5 cycles. The `a` term is physics; the `b` term is the data-driven correction for everything else. Dropping a term gives the data-only and physics-only baselines. |
| `run.py` | Leave-one-cell-out SOH estimation, physics-versus-data plots, and twin forecasts made at cycle 60, plus 20-cycle-ahead errors. |

## Results

From `python run.py` (see `results/summary.md` and the CSVs).

**1. SOH estimation from health indicators, leave-one-cell-out** (mean over the 4 held-out cells)

| model | RMSE (% SOH) | MAE (% SOH) |
|---|---|---|
| linear regression | 3.34 | 3.10 |
| gradient boosting (HistGBR) | 3.16 | 2.68 |
| MLP (32-16) | 10.73 | 8.45 |

The worst-predicted cell is B0006, the only one that starts above rated capacity (SOH 1.02). The small MLP overfits badly with only three training cells, which is a useful lesson in itself. Tuning it properly is extension 1.

![estimation](results/01_soh_estimation.png)

**2. Physics versus data.** SEI growth alone predicts a slowing, square-root-shaped fade. The NASA cells fade almost linearly and much faster, and they partly recover after rest periods. The model is missing mechanisms (lithium plating, loss of active material, deep-discharge damage), *and* it is a different cell (LG M50 NMC811 instead of NASA's 18650). The discharge-curve shapes are nonetheless similar.

![physics](results/03_physics_vs_data.png)

**3. Digital twin** (Kalman update every 5 cycles; forecast drawn from cycle 60 with ±2σ bands)

| model | mean 20-cycle-ahead RMSE (% SOH) |
|---|---|
| hybrid twin (physics + correction) | 3.03 |
| linear trend (data only) | 3.06 |
| physics shape only | 3.24 |

| cell | EOL (SOH < 70 %) predicted at cycle 60: data only / physics only / hybrid | true EOL |
|---|---|---|
| B0005 | 200 / 345 / 166 | 125 |
| B0006 | 102 / 132 / 98 | 109 |
| B0007 | 200 / 347 / 164 | not reached (≥168) |
| B0018 | 99 / 124 / 97 | 97 |

The hybrid is only marginally better on average. All three models predict end of life too late for B0005, because its fade accelerates after cycle 60. An SEI-only physics prior is too optimistic for these cells. These results show why the physics model has to include the dominant degradation mechanisms before a twin can earn its keep (extensions 3 and 4).

![twin](results/04_digital_twin_forecast.png)

## My extensions (TODO)

- [ ] **1. Make the ML honest and better.** Tune the MLP and GBM with *nested* leave-one-cell-out CV, add permutation importance, and try adding `time_to_tmax_s` to see how a leaky feature inflates the scores. *Hint:* the temperature peaks at the end of a full discharge, so this feature is almost the capacity itself.
- [ ] **2. Add a small sequence model.** Train an LSTM or 1D-CNN (PyTorch, CPU) directly on the resampled discharge-voltage curve of the first 1000 s, and compare it with the hand-made indicators. *Hint:* resample each cycle to 100 points over a fixed time window, so it does not depend on the cut-off voltage.
- [ ] **3. Better physics.** Switch PyBaMM to SPMe or DFN and turn on more degradation options (`"lithium plating"`, `"loss of active material"`). Then fit 1-2 rate parameters to B0005's first 60 cycles with `scipy.optimize` instead of using the x300 shortcut. *Hint:* start from the PyBaMM degradation examples and keep the number of cycles small while fitting.
- [ ] **4. A twin that can bend.** Replace the linear correction term with a Gaussian process on the residual (scikit-learn `GaussianProcessRegressor`). Report the 20-cycle RMSE and the EOL error again. *Hint:* use a kernel of `RBF + WhiteKernel`. The uncertainty band should widen as the forecast goes further ahead.
- [ ] **5. Second dataset.** Repeat part 1 on the CALCE CS2 cells or the Severson/Toyota-MIT-Stanford data (124 LFP cells, fast charging). Check whether a model trained on NASA transfers. *Hint:* for Severson, reproduce their "variance of ΔQ(V) between cycles 10 and 100" feature first.
- [ ] **6. SOC and SOH together.** Implement Plett's EKF with a first-order equivalent-circuit model (OCV + R0 + RC) on one NASA discharge, then let the capacity be a slowly varying state. *Hint:* Plett 2004, Part 3 ([doi:10.1016/j.jpowsour.2004.02.033](https://doi.org/10.1016/j.jpowsour.2004.02.033)) treats state and parameter estimation together. The first discharge of each cell can be used to fit the OCV curve.

## Learning resources (free unless stated)

- **PyBaMM**: [docs](https://docs.pybamm.org/), [getting-started tutorial](https://docs.pybamm.org/en/stable/source/examples/notebooks/getting_started/tutorial-1-how-to-run-a-model.html), [coupled degradation example](https://docs.pybamm.org/en/latest/source/examples/notebooks/models/coupled-degradation.html), [parameter sets](https://docs.pybamm.org/en/stable/source/api/parameters/parameter_sets.html), [code](https://github.com/pybamm-team/PyBaMM)
- **G. Plett, Battery Management Systems** (University of Colorado Colorado Springs): free course notes and lecture videos at [mocha-java.uccs.edu/BMS1](http://mocha-java.uccs.edu/BMS1/) and [BMS2](http://mocha-java.uccs.edu/BMS2/), and the [Coursera specialisation](https://www.coursera.org/specializations/algorithms-for-battery-management-systems) (free to audit). The books (*Battery Management Systems*, Vols. I-II, Artech House) are paid.
- **NASA PCoE data repository**: [nasa.gov page](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
- **More data**: [CALCE battery data](https://calce.umd.edu/battery-data), [Severson et al. data](https://data.matr.io/1/), [Battery Archive](https://batteryarchive.org/)
- Papers:
  - K. A. Severson et al., "Data-driven prediction of battery cycle life before capacity degradation", *Nature Energy*, 2019. [doi:10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8)
  - V. Sulzer et al., "Python Battery Mathematical Modelling (PyBaMM)", *J. Open Research Software*, 2021. [doi:10.5334/jors.309](https://doi.org/10.5334/jors.309)
  - S. E. J. O'Kane et al., "Lithium-ion battery degradation: how to model it", *PCCP*, 2022. [doi:10.1039/D2CP00417H](https://doi.org/10.1039/D2CP00417H)
  - C.-H. Chen et al., "Development of Experimental Techniques for Parameterization of Multi-scale Lithium-ion Battery Models", *J. Electrochem. Soc.*, 2020 (the LG M50 parameters). [doi:10.1149/1945-7111/ab9050](https://doi.org/10.1149/1945-7111/ab9050)
  - M. Doyle, T. Fuller, J. Newman, "Modeling of Galvanostatic Charge and Discharge of the Lithium/Polymer/Insertion Cell", *J. Electrochem. Soc.*, 1993. [doi:10.1149/1.2221597](https://doi.org/10.1149/1.2221597)
  - G. Plett, "Extended Kalman filtering for battery management systems of LiPB-based HEV battery packs", *J. Power Sources* 134, 2004: Part 1 (background), [doi:10.1016/j.jpowsour.2004.02.031](https://doi.org/10.1016/j.jpowsour.2004.02.031); Part 3 (state and parameter estimation), [doi:10.1016/j.jpowsour.2004.02.033](https://doi.org/10.1016/j.jpowsour.2004.02.033)

## License

MIT. See [LICENSE](LICENSE). The NASA data is downloaded at run time and is not redistributed here.
