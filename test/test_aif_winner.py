"""
The rule that picks which candidate becomes the AIF.

`earliest_t0` takes the smallest fitted onset out of roughly thirty noisy
fits. That is the minimum of an order statistic, so it does not estimate the
bolus onset -- it estimates the left tail of the fitting error, and one bad
candidate is enough to carry it. These tests build a candidate pool with a
known onset and check that the two replacement rules recover it while the
shipped rule does not.

The cohort evidence for the same effect: sweeping a synthetic delay across 81
studies, 68 agreed better with the commercial reference once the bolus was
moved 1-3 s later, and a uniform +1 s shift was worth +0.043 Dice (better in
67/81) before threshold recalibration.
"""

import numpy as np
import pytest

from perfusion_analysis_toolbox.lib.ParamsCalculator import aif

TR = 1.5
N_T = 40
TRUE_T0 = 6.0


def _gamma_variate(time, t0, alpha=4.0, beta=2.0, scale=100.0):
    x = np.maximum(time - t0, 0.0)
    y = (x ** alpha) * np.exp(-x / beta)
    return y / max(y.max(), 1e-12) * scale


def _pool(with_outlier=True, seed=0):
    """Thirty candidates around a known onset, optionally one wild one."""
    rng = np.random.default_rng(seed)
    time = np.arange(N_T) * TR
    n = 30
    t0 = TRUE_T0 + rng.normal(0, 1.2, n)
    curves = np.array([_gamma_variate(time, v) for v in t0])
    curves += rng.normal(0, 1.5, curves.shape)
    if with_outlier:
        # 20x amplitude and five seconds early: exactly what argmin(t0) hunts.
        curves[7] = _gamma_variate(time, 0.5, scale=2000.0)
        t0[7] = 0.5
    fit_temp = np.column_stack(
        [t0, np.full(n, 4.0), np.full(n, 2.0), np.ones(n)]
    )
    coords = [(0, i, 0) for i in range(n)]
    return time, curves, coords, fit_temp, np.ones(n, dtype=bool)


def _run(mode, with_outlier=True, seed=0):
    time, curves, coords, fit_temp, good = _pool(with_outlier, seed)
    params, curve, coord, info = aif._select_winner(
        mode, curves, coords, fit_temp, good, TR, time
    )
    return params, curve, coord, info, time


def test_earliest_t0_is_captured_by_a_single_outlier():
    params, curve, _, _, _ = _run("earliest_t0")
    assert params[0] == pytest.approx(0.5)      # the outlier, not the truth
    assert curve.max() > 1000.0                 # and its absurd amplitude


@pytest.mark.parametrize("mode", ["medoid", "robust"])
def test_central_rules_recover_the_true_onset(mode):
    params, curve, _, _, time = _run(mode)
    assert abs(params[0] - TRUE_T0) < 1.0
    # The peak lands where a noiseless curve at the true onset puts it.
    ideal = float(time[int(np.argmax(_gamma_variate(time, TRUE_T0)))])
    assert abs(float(time[int(np.argmax(curve))]) - ideal) <= TR


@pytest.mark.parametrize("mode", ["medoid", "robust"])
def test_central_rules_reject_the_outlier_amplitude(mode):
    _, curve, _, _, _ = _run(mode)
    assert curve.max() < 300.0


def test_robust_aggregate_is_not_a_single_candidate():
    """The robust rule averages; it should not return any input curve."""
    time, curves, coords, fit_temp, good = _pool()
    _, curve, _, info, = aif._select_winner(
        "robust", curves, coords, fit_temp, good, TR, time
    )
    assert info["winner"] == "robust"
    assert info["n_candidates"] == len(curves)
    assert not any(np.allclose(curve, c) for c in curves)


def test_default_rule_is_unchanged_so_stored_results_still_reproduce():
    """
    The shipped rule must keep selecting exactly the voxel it always did:
    the published cohort numbers were produced with it.
    """
    time, curves, coords, fit_temp, good = _pool()
    params, curve, coord, _ = aif._select_winner(
        "earliest_t0", curves, coords, fit_temp, good, TR, time
    )
    t0_vals = fit_temp[:, 0].copy()
    t0_vals[~good] = np.inf
    expected = int(np.argmin(t0_vals))
    assert coord == coords[expected]
    assert np.allclose(curve, curves[expected].astype(float))


def test_gated_out_candidates_are_never_selected():
    time, curves, coords, fit_temp, good = _pool()
    good[7] = False                      # gate out the outlier
    for mode in aif.AIF_WINNER_MODES:
        params, curve, coord, _ = aif._select_winner(
            mode, curves, coords, fit_temp, good, TR, time
        )
        assert coord != coords[7]
        assert curve.max() < 300.0


def test_unknown_rule_is_rejected():
    time, curves, coords, fit_temp, good = _pool()
    with pytest.raises(ValueError, match="aif_winner"):
        aif._select_winner("earliest", curves, coords, fit_temp, good, TR, time)


@pytest.mark.parametrize("mode", ["medoid", "robust"])
def test_single_surviving_candidate_is_returned_as_is(mode):
    time, curves, coords, fit_temp, good = _pool()
    good[:] = False
    good[3] = True
    params, curve, coord, _ = aif._select_winner(
        mode, curves, coords, fit_temp, good, TR, time
    )
    assert coord == coords[3]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_central_rules_beat_the_default_across_seeds(seed):
    """Not a lucky draw: the ordering holds over independent noise."""
    err = {}
    for mode in aif.AIF_WINNER_MODES:
        params, _, _, _, _ = _run(mode, seed=seed)
        err[mode] = abs(params[0] - TRUE_T0)
    assert err["medoid"] < err["earliest_t0"]
    assert err["robust"] < err["earliest_t0"]
