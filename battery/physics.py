"""Physics layer: PyBaMM single-particle model (SPM) with SEI growth.

We simulate repeated 1C cycling of a fresh cell with PyBaMM's built-in O'Kane 2022
parameter set (LG M50 21700 NMC811/graphite-SiOx cell, 5 Ah). That is NOT the
same cell as NASA's 2 Ah 18650s -- so we only use the *shape* of the simulated
capacity-fade curve as a physics prior, and let data calibrate the magnitude.
SEI growth is sped up (solvent diffusivity x SEI_SPEEDUP) so a few hundred
simulated cycles show visible fade; this is a teaching shortcut, not a calibration.

Results are cached in data/pybamm_fade.csv (delete it to re-simulate).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "data"
CACHE = ROOT / "pybamm_fade.csv"
SEI_SPEEDUP = 300.0


def _model_and_params():
    import pybamm
    model = pybamm.lithium_ion.SPM({"SEI": "solvent-diffusion limited"})
    params = pybamm.ParameterValues("OKane2022")
    params.update({"SEI solvent diffusivity [m2.s-1]": params["SEI solvent diffusivity [m2.s-1]"] * SEI_SPEEDUP})
    return pybamm, model, params


def simulate_fade(n_cycles: int = 200, force: bool = False) -> pd.DataFrame:
    """Discharge capacity per cycle for CC 1C discharge to 2.5 V / CC-CV charge to 4.2 V."""
    if CACHE.exists() and not force:
        df = pd.read_csv(CACHE)
        if len(df) >= n_cycles:
            return df
    pybamm, model, params = _model_and_params()
    exp = pybamm.Experiment([("Discharge at 1C until 2.5V", "Charge at 1C until 4.2V",
                              "Hold at 4.2V until C/20")] * n_cycles)
    sol = pybamm.Simulation(model, parameter_values=params, experiment=exp).solve(initial_soc=1)
    caps, sei = [], []
    for c in sol.cycles:
        s = c.steps[0]
        q = s["Discharge capacity [A.h]"].entries
        caps.append(q[-1] - q[0])
        sei.append(float(c["Loss of lithium to negative SEI [mol]"].entries[-1]))
    df = pd.DataFrame({"cycle": np.arange(1, len(caps) + 1), "capacity_ah": caps, "li_lost_sei_mol": sei})
    ROOT.mkdir(exist_ok=True)
    df.to_csv(CACHE, index=False)
    return df


def fresh_discharge_curve(c_rate: float = 1.0):
    """(discharged capacity [Ah], voltage [V]) for one CC discharge of a fresh simulated cell."""
    pybamm, model, params = _model_and_params()
    exp = pybamm.Experiment([f"Discharge at {c_rate}C until 2.5V"], period="10 seconds")
    sol = pybamm.Simulation(model, parameter_values=params, experiment=exp).solve(initial_soc=1)
    return sol["Discharge capacity [A.h]"].entries, sol["Voltage [V]"].entries


def fade_shape(fade: pd.DataFrame):
    """Return g(n): normalised physics capacity loss, g(n_ref) = 1, evaluated for any cycle n.

    Cycle 1 is dropped (it includes the first-charge initialisation transient);
    beyond the simulated range g is extrapolated with a fitted a*sqrt(n) + b*n law,
    the classic SEI-growth form.
    """
    f = fade[fade.cycle >= 2]
    n = f.cycle.to_numpy(float) - 1
    loss = (f.capacity_ah.iloc[0] - f.capacity_ah).to_numpy()
    X = np.c_[np.sqrt(n), n]
    coef, *_ = np.linalg.lstsq(X, loss, rcond=None)
    ref = float(np.sqrt(100.0) * coef[0] + 100.0 * coef[1])

    def g(cycles):
        c = np.asarray(cycles, float)
        return (np.sqrt(c) * coef[0] + c * coef[1]) / ref
    return g, coef
