"""
Tests for final-AIF quality control, the profiled fitter and the fallback
hierarchy.

The regression test that matters is `test_clip_destroys_amplitude_legacy`:
it pins the defect in the shipped path with the arithmetic of the study it
was found on, so that a future change to the clip has to confront it rather
than inherit it. It asserts the broken behaviour deliberately. If it ever
fails because the legacy path stopped losing three orders of magnitude,
that is good news and the test should be rewritten, not deleted.
"""
import numpy as np
import pytest

from perfusion_analysis_toolbox.lib.ParamsCalculator import aif as A
from perfusion_analysis_toolbox.lib.ParamsCalculator import aif_fit as F


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def synth(nT=40, TR=1.5, t0=8.0, tp=18.0, alpha=5.0, peak=350.0,
          recirc=0.0, noise=0.0, seed=0):
    """A synthetic arterial curve with known parameters."""
    t = np.arange(nT) * TR
    y = F.gamma_variate(t, t0, tp, alpha, peak)
    if recirc:
        y = y + F.gamma_variate(t, tp + 2.0, tp + (tp - t0) * 1.8,
                                max(alpha / 2.0, 1.0), peak * recirc)
    if noise:
        y = y + np.random.default_rng(seed).normal(0.0, noise * peak, nT)
    return t, y


# ---------------------------------------------------------------------------
# the peak-normalised parameterisation
# ---------------------------------------------------------------------------

def test_peak_normalised_form_peaks_at_tp_with_height_A():
    t = np.linspace(0, 60, 601)
    for alpha in (1.0, 3.0, 7.5, 15.0, 40.0):
        g = F.gamma_variate(t, 6.0, 17.0, alpha, 275.0)
        assert g.max() == pytest.approx(275.0, rel=1e-6)
        assert t[int(np.argmax(g))] == pytest.approx(17.0, abs=0.11)


def test_peak_normalised_form_does_not_overflow_at_large_alpha():
    t = np.linspace(0, 60, 601)
    g = F.gamma_variate(t, 6.0, 17.0, 300.0, 1.0)
    assert np.isfinite(g).all() and g.max() <= 1.0 + 1e-12


def test_legacy_conversion_round_trips_the_curve():
    t = np.arange(40) * 1.5
    for alpha in (2.0, 6.0, 15.0, 25.0):
        g_new = F.gamma_variate(t, 7.0, 19.0, alpha, 300.0)
        p = F.to_legacy_params(7.0, 19.0, alpha, 300.0)
        g_old = A.GVfunction_peak1(p, 1.5, t)
        assert np.allclose(g_new, g_old, rtol=1e-6, atol=1e-6 * 300.0)


# ---------------------------------------------------------------------------
# the defect
# ---------------------------------------------------------------------------

def test_clip_destroys_amplitude_legacy():
    """
    The shipped parameterisation loses three orders of magnitude when the
    shape parameters are clipped and the amplitude is not re-fitted.

    These are `sub-14308f9be0`'s numbers: the aggregate fit converged to
    alpha = 25.30, beta = 0.192 with a peak of ~356 HU, and
    `_select_winner` clipped alpha to 15.0 and beta to 0.300 with `A`
    untouched.
    """
    t = np.arange(42) * 1.5313901901245117
    A_amp = 1.9032803337964039e-4
    before = A.GVfunction_peak1([23.3830, 25.3048, 0.19215, A_amp], 1.53, t)
    after = A.GVfunction_peak1([23.3830, 15.0, 0.30, A_amp], 1.53, t)
    assert before.max() > 300.0
    assert after.max() < 1.0
    assert before.max() / after.max() > 500.0


def test_clip_is_harmless_in_the_peak_normalised_form():
    """
    Clipping alpha changes the shape and leaves the peak where it was.

    Evaluated on a dense grid, because the sampled maximum of a narrow curve
    on a 1.53 s grid is not its analytic maximum -- which is itself a reason
    to prefer a parameterisation whose amplitude is a parameter rather than
    something read off the samples.
    """
    t = np.linspace(0, 64, 6401)
    free = F.gamma_variate(t, 23.38, 28.24, 25.30, 356.0)
    clipped = F.gamma_variate(t, 23.38, 28.24, 15.0, 356.0)
    assert free.max() == pytest.approx(356.0, rel=1e-4)
    assert clipped.max() == pytest.approx(356.0, rel=1e-4)
    # The shape really did move: the clipped curve is wider.
    width = lambda g: float((g > 0.5 * g.max()).sum())        # noqa: E731
    assert width(clipped) > 1.3 * width(free)


# ---------------------------------------------------------------------------
# the fitter
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("alpha", [2.0, 4.0, 8.0])
@pytest.mark.parametrize("peak", [60.0, 350.0])
def test_fitter_recovers_known_parameters(alpha, peak):
    t, y = synth(alpha=alpha, peak=peak)
    r = F.fit_gamma_variate(y, t)
    assert r is not None
    assert r.A == pytest.approx(peak, rel=0.05)
    assert r.tp == pytest.approx(18.0, abs=1.5)
    assert r.alpha == pytest.approx(alpha, rel=0.35)
    assert r.nrmse < 0.02


def test_fitter_is_deterministic():
    t, y = synth(noise=0.05, seed=3)
    a = F.fit_gamma_variate(y, t)
    b = F.fit_gamma_variate(y, t)
    assert (a.t0, a.tp, a.alpha, a.A) == (b.t0, b.tp, b.alpha, b.A)


def test_fitter_survives_delayed_bolus_and_recirculation():
    t, y = synth(t0=20.0, tp=32.0, recirc=0.35, nT=60)
    r = F.fit_gamma_variate(y, t)
    assert r.A == pytest.approx(350.0, rel=0.25)
    assert r.t0 > 10.0


def test_fitter_returns_none_on_a_flat_curve():
    t = np.arange(20) * 1.5
    assert F.fit_gamma_variate(np.zeros(20), t) is None


# ---------------------------------------------------------------------------
# quality control
# ---------------------------------------------------------------------------

def test_qc_passes_a_good_fit():
    t, y = synth(noise=0.02, seed=1)
    r = F.fit_gamma_variate(y, t)
    ok, why, m = F.qc_final_fit(r.curve(t), y, t, params=r.legacy,
                                saturated=r.saturated)
    assert ok, why
    assert 0.9 < m["peak_ratio"] < 1.1


def test_qc_catches_a_collapsed_amplitude():
    t, y = synth()
    gv = F.gamma_variate(t, 8.0, 18.0, 5.0, 0.35)      # the shipped failure
    ok, why, m = F.qc_final_fit(gv, y, t)
    assert not ok
    assert any("peak ratio" in w for w in why)


def test_qc_catches_a_saturated_shape_parameter():
    t, y = synth()
    r = F.fit_gamma_variate(y, t)
    ok, why, _ = F.qc_final_fit(r.curve(t), y, t,
                                saturated=["alpha_at_upper_bound"])
    assert not ok and any("saturated" in w for w in why)


def test_qc_does_not_count_t0_at_zero_as_a_failure():
    """A bolus already arriving in the first frame is physics, not a bound."""
    t, y = synth(t0=0.0, tp=9.0)
    r = F.fit_gamma_variate(y, t)
    ok, why, m = F.qc_final_fit(r.curve(t), y, t,
                                saturated=["t0_at_lower_bound"])
    assert ok, why
    assert m["saturated_benign"] == ["t0_at_lower_bound"]


def test_qc_catches_an_unsampled_descending_limb():
    t, y = synth(nT=14, t0=8.0, tp=18.0)               # peaks near the end
    r = F.fit_gamma_variate(y, t)
    ok, why, _ = F.qc_final_fit(r.curve(t), y, t)
    assert not ok
    assert any("after the peak" in w for w in why)


def test_qc_catches_a_fit_that_missed_the_peak_in_time():
    t, y = synth()
    gv = F.gamma_variate(t, 25.0, 38.0, 5.0, 350.0)
    ok, why, _ = F.qc_final_fit(gv, y, t)
    assert not ok and any("frames from measured" in w for w in why)


def test_first_pass_end_ignores_a_noisy_post_peak_sample():
    t, y = synth(nT=40)
    y[int(np.argmax(y)) + 2] += 40.0                   # one spike
    assert F.first_pass_end(y) > int(np.argmax(y)) + 3


def test_first_pass_end_stops_at_a_recirculation_plateau():
    t, y = synth(nT=42)
    y[25:] = np.maximum(y[25:], 0.2 * y.max())         # plateau at 20%
    e = F.first_pass_end(y)
    assert int(np.argmax(y)) < e < 42


# ---------------------------------------------------------------------------
# the hierarchy
# ---------------------------------------------------------------------------

def test_hierarchy_accepts_a_good_aggregate_fit():
    t, y = synth(noise=0.02, seed=5)
    r = F.fit_gamma_variate(y, t)
    out = F.select_final_aif(y, t, shipped_curve=r.curve(t),
                             shipped_params=r.legacy, shipped_saturated=[])
    assert out["method"] == "aggregate_fit" and out["fallback_level"] == 1


def test_hierarchy_refits_a_collapsed_aggregate_fit():
    t, y = synth(noise=0.02, seed=5)
    broken = F.gamma_variate(t, 8.0, 18.0, 5.0, 0.35)
    out = F.select_final_aif(y, t, shipped_curve=broken,
                             shipped_params=[8.0, 15.0, 0.3, 1e-4],
                             shipped_saturated=["alpha_at_bound"])
    assert out["method"] == "refit" and out["fallback_level"] == 2
    assert out["curve"].max() == pytest.approx(y.max(), rel=0.2)


def test_hierarchy_flags_an_unusable_measured_curve():
    t = np.arange(30) * 1.5
    y = np.random.default_rng(0).normal(0.0, 3.0, 30)   # no bolus at all
    out = F.select_final_aif(y, t, shipped_curve=np.zeros(30),
                             shipped_params=[0.0, 1.0, 1.0, 0.0])
    assert out["flagged"] and out["method"] == "flagged"
    assert out["fallback_level"] == 4


def test_measured_fallback_is_baseline_corrected_and_non_negative():
    t, y = synth(noise=0.03, seed=7)
    y = y + 12.0                                        # baseline offset
    curve, ok, why, m = F.prepare_measured_aif(y, t)
    assert ok, why
    assert (curve >= 0).all()
    assert m["baseline_removed"] > 5.0


def test_measured_fallback_rejects_a_curve_with_no_arterial_signal():
    t, y = synth(peak=12.0, noise=0.01)
    _, ok, why, _ = F.prepare_measured_aif(y, t)
    assert not ok and any("below" in w for w in why)


# ---------------------------------------------------------------------------
# the pipeline surface
# ---------------------------------------------------------------------------

def test_defaults_leave_the_shipped_path_untouched():
    from perfusion_analysis_toolbox import PerfusionSettings
    s = PerfusionSettings()
    assert s.aif_fit_method == "legacy"
    assert s.aif_final_qc is False
    assert s.aif_fallback == "none"
    assert s.aif_consistency is False


def test_select_winner_profiled_returns_legacy_parameters():
    """The profiled branch must speak the stored parameterisation."""
    TR = 1.5
    t = np.arange(40) * TR
    curves = np.array([F.gamma_variate(t, 8.0, 18.0, 5.0, 300.0 + 10 * i)
                       for i in range(6)])
    fit_temp = np.tile(
        F.to_legacy_params(8.0, 18.0, 5.0, 300.0), (6, 1))
    good = np.ones(6, bool)
    p, conc, coord, info = A._select_winner(
        "robust", curves, [(0, i, i) for i in range(6)], fit_temp, good,
        TR, t, fit_method="profiled")
    assert info["fit_method"] == "profiled"
    gv = A.GVfunction_peak1(p, TR, t)
    assert gv.max() == pytest.approx(conc.max(), rel=0.15)


# ---------------------------------------------------------------------------
# "is this a bolus at all"
# ---------------------------------------------------------------------------

def test_peak_width_rejects_a_two_frame_spike():
    """`sub-bb34b2acd7`'s aggregate: two frames in an otherwise flat series."""
    y = np.full(42, -8.0)
    y[14], y[15] = 209.0, 415.9
    assert F.peak_width_frames(y) < F.MIN_PEAK_WIDTH_FRAMES


def test_peak_width_rejects_an_alternating_spike_train():
    """`sub-9617ed7f0a`: isolated spikes over a negative floor."""
    y = np.full(21, -59.0)
    y[7], y[9], y[19] = 514.7, 317.8, 173.2
    assert F.peak_width_frames(y) < F.MIN_PEAK_WIDTH_FRAMES


def test_peak_width_survives_a_single_frame_dropout():
    """
    `sub-5e8f0025f1`: a real bolus with one frame punched out of its
    shoulder. Without the median filter this reads as two frames wide.
    """
    t, y = synth(nT=42, t0=15.0, tp=23.0, alpha=4.0, peak=470.0)
    k = int(np.argmax(y))
    y[k - 1] = 0.30 * y[k]          # one frame punched out of the shoulder
    y[k + 1] = 0.27 * y[k]
    raw = F.peak_width_frames(y, median_filter_width=0)
    filtered = F.peak_width_frames(y)
    assert raw < F.MIN_PEAK_WIDTH_FRAMES
    assert filtered >= F.MIN_PEAK_WIDTH_FRAMES
    assert filtered > raw


def test_qc_flags_a_spike_as_not_a_bolus():
    y = np.full(42, -8.0)
    y[14], y[15] = 209.0, 415.9
    t = np.arange(42) * 1.53
    r = F.fit_gamma_variate(y, t)
    ok, why, m = F.qc_final_fit(r.curve(t), y, t)
    assert not ok and any("spike, not a bolus" in w for w in why)
    assert m["peak_width_frames"] < 3


def test_hierarchy_flags_a_spike_at_level_four():
    y = np.full(42, -8.0)
    y[14], y[15] = 209.0, 415.9
    t = np.arange(42) * 1.53
    out = F.select_final_aif(y, t)
    assert out["flagged"] and out["fallback_level"] == 4


# ---------------------------------------------------------------------------
# fixes from the numerical audit
# ---------------------------------------------------------------------------

def test_minimum_arterial_peak_is_applied_at_every_level():
    """
    A fit can be faithful to a curve that is not arterial.

    `sub-574ef60d25`'s measured aggregate peaks at 22.3 HU and was fitted
    well enough to pass every fidelity check, so it shipped a refit AIF
    unflagged. The 30 HU floor existed but was asked only at level 3.
    """
    t, y = synth(nT=42, peak=22.0, noise=0.01, seed=11)
    r = F.fit_gamma_variate(y, t)
    ok, why, m = F.qc_final_fit(r.curve(t), y, t, params=r.legacy,
                                saturated=r.saturated)
    assert not ok
    assert any("below 30 HU" in w for w in why)
    assert m["peak_measured"] == pytest.approx(22.0, rel=0.15)


def test_a_low_amplitude_curve_reaches_level_four_not_level_two():
    t, y = synth(nT=42, peak=22.0, noise=0.01, seed=11)
    out = F.select_final_aif(y, t)
    assert out["flagged"] and out["fallback_level"] == 4


def test_an_adequate_arterial_peak_still_passes():
    """The floor must not fire on an ordinary examination."""
    t, y = synth(nT=42, peak=350.0, noise=0.02, seed=12)
    r = F.fit_gamma_variate(y, t)
    ok, why, _ = F.qc_final_fit(r.curve(t), y, t, params=r.legacy,
                                saturated=r.saturated)
    assert ok, why


def test_shape_fields_are_nulled_when_no_gamma_variate_ships():
    """
    `aif_params.json` must not describe a fit that was rejected.

    Driven through the real arterial stage so that what is checked is the
    record the pipeline writes, not a reconstruction of it.
    """
    TR = 1.53
    nT = 42
    t = np.arange(nT) * TR
    # A two-frame spike: no level of the hierarchy can fit it, so the
    # measured curve ships and there are no shape parameters to report.
    spike = np.full(nT, -8.0)
    spike[14], spike[15] = 209.0, 415.9
    curves = np.tile(spike, (8, 1)).astype(float)
    fit_temp = np.tile(F.to_legacy_params(20.0, 23.0, 5.0, 400.0), (8, 1))
    good = np.ones(8, bool)
    out = A._fit_aif_global(
        [(0, i, 0) for i in range(8)], curves, None, TR,
        gates={"mode": "test"}, winner="robust",
        final_qc=True, fallback="hierarchical")
    pd = out["params"]
    assert pd["aif_final_method"] in ("measured", "flagged")
    for k in ("t0_s", "alpha", "beta", "A"):
        assert pd[k] is None, f"{k} still describes the rejected fit"
    assert pd["peak_gv"] == pytest.approx(float(np.max(out["gv"])), rel=1e-9)


def test_shape_fields_are_kept_when_a_fit_does_ship():
    TR = 1.53
    nT = 42
    t = np.arange(nT) * TR
    good_curve = F.gamma_variate(t, 9.0, 19.0, 5.0, 350.0)
    curves = np.tile(good_curve, (8, 1))
    fit_temp = np.tile(F.to_legacy_params(9.0, 19.0, 5.0, 350.0), (8, 1))
    out = A._fit_aif_global(
        [(0, i, 0) for i in range(8)], curves, None, TR,
        gates={"mode": "test"}, winner="robust",
        final_qc=True, fallback="hierarchical")
    pd = out["params"]
    assert pd["aif_final_method"] in ("aggregate_fit", "refit")
    assert pd["alpha"] is not None and pd["beta"] is not None
