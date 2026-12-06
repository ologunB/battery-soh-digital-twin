"""Download the NASA PCoE Li-ion battery ageing data (cells B0005, B0006, B0007, B0018)
and turn each discharge cycle into one row of health indicators.

About the data (from NASA's README, shipped in data/nasa/README.txt): 18650 Li-ion
cells, 2.0 Ah rated, room temperature (24 C). Charge: CC 1.5 A to 4.2 V, then CV
until 20 mA. Discharge: CC 2 A down to 2.7 / 2.5 / 2.2 / 2.5 V (cells 5 / 6 / 7 / 18).
Tests stopped at end of life = 30 % fade (2.0 Ah -> 1.4 Ah).

Source. NASA Ames Prognostics Center of Excellence, "Battery Data Set"
(B. Saha and K. Goebel, 2007). NASA's original zip link is no longer served (the
dataset page https://data.nasa.gov/dataset/li-ion-battery-aging-datasets currently
lists no files), so we download the unmodified .mat files from a widely used
public mirror and check their SHA-256 hashes. If you obtain the official zip, just
drop the four .mat files into data/nasa/ -- the hashes are checked either way.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

CELLS = ["B0005", "B0006", "B0007", "B0018"]
MIRROR = "https://raw.githubusercontent.com/XiuzeZhou/RUL/main/datasets/NASA/"
SHA256 = {
    "B0005": "0eae4585baf3f200c09fe24c5ab884f1889679fc75206ca1aa19da704104f0b0",
    "B0006": "fa818ab4db5db8ab21e910b6dd6c3e20d3761bb9672089e1a4de8f96074616c5",
    "B0007": "d022afa086efaf54ab5b63f05220f5be178c8027e2fa8d68589db0e85a441a3b",
    "B0018": "d1e6c923a43ea1c9666b3a90bbb521757a067fd60b4d17dbfaa49c50b179da69",
}
RATED_AH = 2.0
ROOT = Path(__file__).resolve().parent.parent / "data"
RAW, PROCESSED = ROOT / "nasa", ROOT / "nasa_features.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for c in CELLS:
        dst = RAW / f"{c}.mat"
        if not dst.exists():
            print(f"downloading {c}.mat (~8-16 MB) ...")
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(MIRROR + f"{c}.mat", tmp)
            tmp.rename(dst)
        if sha256(dst) != SHA256[c]:
            raise RuntimeError(f"{dst} has an unexpected SHA-256; delete it and re-run")


# ----------------------------------------------------------------------------- features
def _time_between(t, v, v_hi, v_lo):
    """Seconds for the discharge voltage to fall from v_hi to v_lo (equal-voltage-drop interval)."""
    i_hi = np.argmax(v <= v_hi)
    i_lo = np.argmax(v <= v_lo)
    if v[i_lo] > v_lo or i_lo <= i_hi:
        return np.nan
    return float(t[i_lo] - t[i_hi])


def _charge_features(d):
    t, v, i = d["Time"], d["Voltage_measured"], d["Current_measured"]
    reach = np.argmax(v >= 4.195)
    cc_time = float(t[reach]) if (reach > 0 and v[reach] >= 4.195) else np.nan  # nan if already at 4.2 V
    end = np.argmax((t > t[reach]) & (i < 0.02)) if reach else 0
    cv_time = float(t[end] - t[reach]) if end > reach else np.nan
    return cc_time, cv_time, float(np.max(d["Temperature_measured"]))


def _discharge_features(d):
    t, v, T = d["Time"], d["Voltage_measured"], d["Temperature_measured"]
    k = max(1, int(np.argmax(t >= 10)))            # a sample about 10 s into the discharge
    return {
        "v_drop_time_38_35": _time_between(t, v, 3.8, 3.5),
        "v_at_300s": float(np.interp(300, t, v)),
        "v_at_1000s": float(np.interp(1000, t, v)),
        "ir_drop_ohm": float((v[0] - v[k]) / 2.0),    # ~ ohmic + fast polarisation resistance (2 A load)
        "temp_rise_600s": float(np.interp(600, t, T) - T[0]),
        "time_to_tmax_s": float(t[np.argmax(T)]),
    }


def build_features(force: bool = False) -> pd.DataFrame:
    """One row per discharge cycle. Target: soh = capacity / 2.0 Ah."""
    if PROCESSED.exists() and not force:
        return pd.read_csv(PROCESSED)
    download()
    rows = []
    for c in CELLS:
        cycles = loadmat(RAW / f"{c}.mat", simplify_cells=True)[c]["cycle"]
        last_charge = None
        n = 0
        for cyc in cycles:
            if cyc["type"] == "charge":
                last_charge = cyc["data"]
            elif cyc["type"] == "discharge":
                d = cyc["data"]
                if last_charge is None or len(d["Time"]) < 50:
                    continue
                n += 1
                cc, cv, tmax_c = _charge_features(last_charge)
                rows.append({"cell": c, "cycle": n, "capacity_ah": float(d["Capacity"]),
                             "soh": float(d["Capacity"]) / RATED_AH,
                             "cc_charge_time": cc, "cv_charge_time": cv, "charge_tmax": tmax_c,
                             **_discharge_features(d)})
    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED, index=False)
    return df


def discharge_curve(cell: str, n: int):
    """(discharged capacity [Ah], voltage [V]) of the n-th discharge (1-based) of a cell."""
    download()
    cycles = loadmat(RAW / f"{cell}.mat", simplify_cells=True)[cell]["cycle"]
    dis = [c["data"] for c in cycles if c["type"] == "discharge" and len(c["data"]["Time"]) >= 50]
    d = dis[n - 1]
    q = np.concatenate([[0], np.cumsum(np.abs(d["Current_measured"][1:]) * np.diff(d["Time"]))]) / 3600
    return q, d["Voltage_measured"]


if __name__ == "__main__":
    print(build_features(force=True).groupby("cell").agg(cycles=("cycle", "max"), soh_first=("soh", "first"),
                                                          soh_last=("soh", "last")))
