"""Checks (run: python -m pytest -q)."""
import numpy as np

from battery.twin import KalmanTwin, run_twin


def g(n):
    return np.sqrt(np.asarray(n, float)) / 10.0


def test_twin_recovers_known_parameters():
    rng = np.random.default_rng(0)
    cyc = np.arange(1, 201)
    soh = 0.95 - 0.08 * g(cyc) - 0.05 * cyc / 100 + 0.003 * rng.standard_normal(cyc.size)
    tw, errs, _ = run_twin(cyc, soh, g, (True, True, True), every=2)
    assert np.allclose(tw.x, [0.95, 0.08, 0.05], atol=0.02)
    assert np.sqrt(np.mean(errs ** 2)) < 0.01


def test_eol_found_when_line_crosses_threshold():
    tw = KalmanTwin(g, (True, False, True))
    tw.x = np.array([1.0, 0.3])    # SOH = 1 - 0.3 n/100 -> 0.7 at n = 100
    assert tw.eol_cycle(0.7) in (100, 101)
