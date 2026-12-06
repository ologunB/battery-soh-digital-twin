"""Battery state-of-health (SOH): data-driven estimation, PyBaMM physics, and a small digital twin.

    python run.py

1. Load NASA PCoE cells B0005/6/7/18 and extract health indicators per discharge cycle.
2. Estimate SOH from those indicators (no capacity input) with leave-one-cell-out CV:
   linear regression, gradient boosting, small MLP (scikit-learn).
3. Simulate SEI-driven fade with PyBaMM (SPM + SEI) and compare with the measured fade.
4. Digital twin: Kalman-filter update of a physics + data model from periodic check-ups;
   compare 20-cycle-ahead forecasts and end-of-life predictions.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from battery.data import CELLS, build_features, discharge_curve
from battery.physics import fade_shape, fresh_discharge_curve, simulate_fade
from battery.twin import VARIANTS, run_twin

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

# Health indicators available on-board without a full capacity test.
# 'time_to_tmax_s' is deliberately left out: the temperature peaks at the END of a
# full discharge, so it is almost the capacity itself in disguise (try adding it!).
FEATURES = ["cc_charge_time", "cv_charge_time", "charge_tmax", "v_drop_time_38_35",
            "v_at_300s", "v_at_1000s", "ir_drop_ohm", "temp_rise_600s"]

MODELS = {
    "linear regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
    "gradient boosting": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
    "MLP (32-16)": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                         MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=3000, random_state=0)),
}


def estimation(df):
    rows, preds = [], {}
    for name, make in MODELS.items():
        for test in CELLS:
            tr, te = df[df.cell != test], df[df.cell == test]
            m = make().fit(tr[FEATURES], tr.soh)
            p = m.predict(te[FEATURES])
            preds[(name, test)] = p
            rows.append({"model": name, "test cell": test,
                         "RMSE (% SOH)": 100 * np.sqrt(mean_squared_error(te.soh, p)),
                         "MAE (% SOH)": 100 * mean_absolute_error(te.soh, p)})
    res = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, c in zip(axs, CELLS):
        te = df[df.cell == c]
        ax.plot(te.cycle, te.soh * 100, "k.", ms=3, label="measured")
        for name in MODELS:
            ax.plot(te.cycle, preds[(name, c)] * 100, lw=1.2, label=name)
        ax.set(title=f"{c} (held out)", xlabel="cycle")
    axs[0].set_ylabel("SOH [% of 2.0 Ah]"); axs[0].legend(fontsize=7)
    fig.suptitle("SOH estimation from charge/discharge health indicators, leave-one-cell-out")
    fig.tight_layout(); fig.savefig(OUT / "01_soh_estimation.png"); plt.close(fig)

    # which indicators matter? (permutation importance would be better -- see TODOs)
    corr = df[FEATURES + ["soh"]].corr()["soh"].drop("soh").sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(corr.index, corr.values); ax.set(xlabel="Pearson correlation with SOH", title="Health indicators")
    fig.tight_layout(); fig.savefig(OUT / "02_feature_correlation.png"); plt.close(fig)
    return res


def physics(df):
    from battery.physics import CACHE
    cached = CACHE.exists()
    t0 = time.time()
    fade = simulate_fade(200)
    sim_s = "loaded from cache" if cached else f"simulated in {time.time() - t0:.1f} s"
    g, coef = fade_shape(fade)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for c in CELLS:
        d = df[df.cell == c]
        axs[0].plot(d.cycle, d.soh / d.soh.iloc[:3].mean() * 100, ".", ms=3, label=f"NASA {c}")
    f = fade[fade.cycle >= 2]
    axs[0].plot(f.cycle - 1, f.capacity_ah / f.capacity_ah.iloc[0] * 100, "k-", lw=2,
                label=f"PyBaMM SPM+SEI (x{300} SEI rate)")
    axs[0].set(xlabel="cycle", ylabel="capacity [% of initial]", title="Measured fade vs SEI-only physics")
    axs[0].legend(fontsize=7)

    q_sim, v_sim = fresh_discharge_curve(1.0)
    q_nasa, v_nasa = discharge_curve("B0005", 1)
    axs[1].plot(q_nasa / q_nasa.max(), v_nasa, label="NASA B0005, cycle 1 (2 A ~ 1C)")
    axs[1].plot(q_sim / q_sim.max(), v_sim, label="PyBaMM SPM, LG M50 params, 1C")
    axs[1].set(xlabel="normalised discharged capacity [-]", ylabel="voltage [V]",
               title="Discharge curve shape: different cells, similar physics")
    axs[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "03_physics_vs_data.png"); plt.close(fig)
    return g, coef, sim_s, fade


def twin(df, g):
    rows = []
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, c in zip(axs, CELLS):
        d = df[df.cell == c]
        cyc, soh = d.cycle.to_numpy(), d.soh.to_numpy()
        below = np.nonzero(soh < 0.7)[0]
        true_eol = int(cyc[below[0]]) if below.size else None
        ax.plot(cyc, soh * 100, "k.", ms=3, label="measured")
        for name, use in VARIANTS.items():
            # what the twin believed at cycle 60, forecast forward
            tw60, _, _ = run_twin(cyc[cyc <= 60], soh[cyc <= 60], g, use)
            n = np.arange(1, 200)
            m, s = tw60.predict(n)
            line, = ax.plot(n, m * 100, lw=1.2, label=name)
            ax.fill_between(n, (m - 2 * s) * 100, (m + 2 * s) * 100, color=line.get_color(), alpha=0.12)
            _, errs, eol = run_twin(cyc, soh, g, use)
            rows.append({"cell": c, "model": name,
                         "20-cycle-ahead RMSE (% SOH)": 100 * np.sqrt(np.mean(errs ** 2)),
                         "EOL predicted at cycle 60": eol, "true EOL (SOH<70 %)": true_eol})
        ax.axvline(60, color="grey", ls=":"); ax.axhline(70, color="r", ls="--", lw=0.8)
        ax.set(title=f"{c}: forecast made at cycle 60", xlabel="cycle", ylim=(50, 105))
    axs[0].set_ylabel("SOH [%]"); axs[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "04_digital_twin_forecast.png"); plt.close(fig)
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))


def main():
    t0 = time.time()
    df = build_features()
    est = estimation(df)
    g, coef, sim_s, fade = physics(df)
    tw = twin(df, g)
    est_mean = est.groupby("model")[["RMSE (% SOH)", "MAE (% SOH)"]].mean().round(2)
    tw_mean = tw.groupby("model")["20-cycle-ahead RMSE (% SOH)"].mean().round(2)
    est.round(2).to_csv(OUT / "soh_estimation_per_cell.csv", index=False)
    tw.round(3).to_csv(OUT / "twin_per_cell.csv", index=False)
    lines = ["# Results (generated by run.py)\n",
             f"Data: NASA PCoE cells {', '.join(CELLS)} -- {len(df)} discharge cycles.\n",
             "## 1. SOH estimation, leave-one-cell-out (mean over the 4 held-out cells)\n",
             md_table(est_mean.reset_index()),
             "\n## 2. PyBaMM physics\n",
             f"SPM + SEI (O'Kane 2022 params, SEI rate x300): {len(fade)} cycles {sim_s}; fitted loss law a*sqrt(n) + b*n with a={coef[0]:.4f} Ah, b={coef[1]:.5f} Ah/cycle.\n",
             "## 3. Digital twin (check-up every 5 cycles)\n"]
    lines.append("| model | mean 20-cycle-ahead RMSE (% SOH) |\n|---|---|")
    lines += [f"| {k} | {v:.2f} |" for k, v in tw_mean.items()]
    lines.append("\n| cell | model | EOL predicted at cycle 60 | true EOL |\n|---|---|---|---|")
    for _, r in tw.iterrows():
        fmt = lambda v: "not reached" if v is None or pd.isna(v) else str(int(v))  # noqa: E731
        lines.append(f"| {r['cell']} | {r['model']} | {fmt(r['EOL predicted at cycle 60'])} | {fmt(r['true EOL (SOH<70 %)'])} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nDone in {time.time()-t0:.1f} s. Figures in {OUT}/")


if __name__ == "__main__":
    main()
