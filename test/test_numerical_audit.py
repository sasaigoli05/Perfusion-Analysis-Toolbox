"""
Regression tests for the tracer-kinetic numerical audit.

Three kinds of test here, and they have different jobs.

**Correctness tests** pin properties that must hold for the implementation
to be right at all: the frame interval cancels between the forward and
inverse model, a one-frame impulse residue recovers its delay exactly, and
the recovered flow is proportional to the true flow.

**Characterisation tests** pin the *measured* behaviour of the shipped
configuration -- the transit-time-dependent CBF attenuation and the Tmax
offset. They assert numbers that are not 1.0 and not 0.0, deliberately.
They exist so that a future change to the regularisation has to confront
what it moves, and so that the figures in the audit cannot silently go
stale. Loose bounds, because the point is to catch a change of character,
not to freeze a decimal.

**Guard tests** pin the things that would be easy to break by accident:
that the bench still equals the pipeline, and that the simulation uses
clinical flow units -- a simulation left in s^-1 produces tissue curves
four orders of magnitude too large, on which every ratio is still correct
and all realistic noise is invisible.
"""
import numpy as np
import pytest

from tools.numaudit import bench as B


TR = 1.53
NT = 42


# ---------------------------------------------------------------------------
# correctness
# ---------------------------------------------------------------------------

def test_bench_reproduces_the_pipeline():
    ok, d_cbf, d_tmax = B.check_reproduces_pipeline()
    assert ok, f"bench has drifted: dCBF {d_cbf:.2e}, dTmax {d_tmax:.2e}"


@pytest.mark.parametrize("mtt", [3.0, 8.0, 14.0])
def test_frame_interval_cancels_between_forward_and_inverse(mtt):
    """
    The dt in the forward model and the 1/TR in the inverse must cancel.

    With an exact inverse and no smoothing this is the whole content of the
    estimator, so any missing or doubled factor shows up as a clean factor
    of TR rather than hidden under regularisation.
    """
    t = np.arange(60) * TR
    ca = B.gamma_aif(t)
    C = B.tissue_curve(ca, t, 50.0, mtt, 0.0)
    r = B.deconvolve(C[None, :], ca, TR, exact=True, smooth=False,
                     clip=False, smooth_aif=False)
    assert float(r.cbf[0]) * 6000.0 / 50.0 == pytest.approx(1.0, abs=0.01)


def test_impulse_residue_recovers_its_delay_exactly():
    """
    No indexing error: a one-frame residue at a whole number of frames is
    recovered at exactly that frame by the shipped configuration.
    """
    from tools.numaudit import tmax as T
    t = np.arange(NT) * TR
    ca = B.gamma_aif(t)
    for k in (0, 2, 4, 6):
        C = T.impulse_curve(ca, t, 50.0, k * TR, TR)[None, :]
        r = B.deconvolve(C, ca, TR, **B.SHIPPED)
        assert float(r.tmax[0]) == pytest.approx(k * TR, abs=1e-9)


@pytest.mark.parametrize("flow", [10.0, 25.0, 50.0, 80.0])
def test_recovered_flow_is_proportional_to_true_flow(flow):
    """
    The estimator is linear in flow; the bias is a property of shape.

    The absolute value is not the point here -- it is checked below -- so
    this asserts that every flow recovers the *same* fraction.
    """
    t = np.arange(NT) * TR
    ca = B.gamma_aif(t)
    C = B.tissue_curve(ca, t, flow, 5.0, 0.0)
    r = B.deconvolve(C[None, :], ca, TR, **B.SHIPPED)
    assert float(r.cbf[0]) * 6000.0 / flow == pytest.approx(0.533, rel=0.01)


def test_circulant_matrix_is_the_convolution_it_claims_to_be():
    """G @ R must reproduce the discrete convolution, to machine precision."""
    from scipy.linalg import circulant
    rng = np.random.default_rng(0)
    n = 32
    a = np.abs(rng.normal(size=n))
    r = np.abs(rng.normal(size=n))
    direct = np.array([sum(a[(i - j) % n] * r[j] for j in range(n))
                       for i in range(n)])
    assert np.allclose(circulant(a) @ r, direct, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# characterisation: these assert the bias, on purpose
# ---------------------------------------------------------------------------

# (mean transit time, bolus delay) -> fraction of the true flow recovered by
# the shipped configuration. Both arguments matter and they pull opposite
# ways: a longer transit time is attenuated LESS, a longer delay MORE. The
# published cohort figures -- 0.293, 0.432, 0.567, 0.723 -- are the medians
# over the delay set {0, 2, 5} s, which is why they are the delay-2 column
# rather than the delay-0 one.
@pytest.mark.parametrize("mtt,delay,expected", [
    (3.0, 0.0, 0.418), (3.0, 2.0, 0.293), (3.0, 5.0, 0.287),
    (5.0, 0.0, 0.533), (5.0, 2.0, 0.432), (5.0, 5.0, 0.426),
    (8.0, 0.0, 0.647), (8.0, 2.0, 0.567), (8.0, 5.0, 0.563),
    (14.0, 0.0, 0.778), (14.0, 2.0, 0.723), (14.0, 5.0, 0.713),
])
def test_cbf_attenuation_depends_on_transit_time_and_delay(mtt, delay,
                                                           expected):
    """
    The shipped configuration recovers this fraction of the true flow.

    Not a target. A measurement, pinned so that a change to the
    regularisation cannot move it unnoticed.
    """
    t = np.arange(NT) * TR
    ca = B.gamma_aif(t)
    C = B.tissue_curve(ca, t, 50.0, mtt, delay)
    r = B.deconvolve(C[None, :], ca, TR, **B.SHIPPED)
    assert float(r.cbf[0]) * 6000.0 / 50.0 == pytest.approx(expected, abs=0.01)


def test_delay_and_transit_time_pull_opposite_ways():
    """
    Longer transit time is attenuated less; longer delay, more. Stating it
    as a test because the two partly cancel in ischaemic tissue, and a
    narrative that mentions only one of them is wrong about the magnitude.
    """
    t = np.arange(NT) * TR
    ca = B.gamma_aif(t)

    def rec(mtt, delay):
        C = B.tissue_curve(ca, t, 50.0, mtt, delay)
        return float(B.deconvolve(C[None, :], ca, TR, **B.SHIPPED).cbf[0])

    assert rec(14.0, 0.0) > rec(3.0, 0.0)        # transit time
    assert rec(5.0, 0.0) > rec(5.0, 5.0)         # delay


def test_attenuation_is_monotone_in_transit_time():
    t = np.arange(NT) * TR
    ca = B.gamma_aif(t)
    got = []
    for mtt in (3.0, 5.0, 8.0, 14.0):
        C = B.tissue_curve(ca, t, 50.0, mtt, 0.0)
        got.append(float(B.deconvolve(C[None, :], ca, TR,
                                      **B.SHIPPED).cbf[0]))
    assert got == sorted(got), "attenuation must weaken as transit time grows"


def test_truncation_is_the_dominant_term_not_the_smoothing():
    """
    Removing the residue smoothing changes little; removing the truncation
    changes a great deal. If this ever reverses, the attribution in
    DECONVOLUTION_BIAS_ANALYSIS.md is wrong.
    """
    t = np.arange(NT) * TR
    ca = B.gamma_aif(t)
    C = B.tissue_curve(ca, t, 50.0, 3.0, 0.0)[None, :]
    shipped = float(B.deconvolve(C, ca, TR, **B.SHIPPED).cbf[0])
    no_smooth = float(B.deconvolve(C, ca, TR,
                                   **{**B.SHIPPED, "smooth": False}).cbf[0])
    exact = float(B.deconvolve(C, ca, TR,
                               **{**B.SHIPPED, "exact": True}).cbf[0])
    assert no_smooth / shipped < 1.1
    assert exact / shipped > 1.5


def test_exact_inverse_is_unusable_at_realistic_noise():
    """
    The noise-free result must not be read as a recommendation.

    At the cohort's measured noise level the unregularised inverse returns
    flows two to three orders of magnitude too high. This test is the
    guard against anyone -- including a future reader of the noise-free
    table -- concluding that the truncation should simply be removed.
    """
    rng = np.random.default_rng(1)
    t = np.arange(NT) * TR
    ca = B.gamma_aif(t)
    C = np.array([B.tissue_curve(ca, t, 50.0, m, 0.0)
                  for m in (3.0, 5.0, 8.0, 14.0)])
    C = C + rng.normal(0.0, 2.0, C.shape)
    exact = B.deconvolve(C, ca, TR, **{**B.SHIPPED, "exact": True})
    ratios = exact.cbf * 6000.0 / 50.0
    assert np.median(ratios) > 10.0


# ---------------------------------------------------------------------------
# guards
# ---------------------------------------------------------------------------

def test_tissue_curves_are_in_hounsfield_units():
    """
    A tissue curve at 50 mL/100 g/min peaks in the tens of HU, not the
    tens of thousands. Catching this matters because every *ratio* stays
    correct when the units are wrong, so the error hides.
    """
    t = np.arange(NT) * TR
    ca = B.gamma_aif(t)
    peak = B.tissue_curve(ca, t, 50.0, 5.0, 0.0).max()
    assert 1.0 < peak < 100.0, f"tissue peak {peak:.1f} HU is not physical"


@pytest.mark.parametrize("mtt,flow", [(4.0, 50.0), (14.0, 50.0),
                                      (14.0, 10.0)])
def test_cbv_is_exact_against_the_discrete_transit_time(mtt, flow):
    """
    `cbv.cal` recovers the volume integral exactly.

    Scored against `discrete_transit_time`, not against the analytic MTT:
    the forward model samples the residue, and the sampled residue's
    integral is not the analytic one. Against the analytic value this test
    would report a 20% error at a 4 s transit time, and the error would be
    the simulation's.
    """
    from perfusion_analysis_toolbox.lib.ParamsCalculator import cbv as CBVmod
    nT = 150
    t = np.arange(nT) * TR
    ca = B.gamma_aif(t)
    C = B.tissue_curve(ca, t, flow, mtt, 0.0)
    vol = C.reshape(1, 1, 1, nT)
    mask = np.ones((1, 1, 1), bool)
    est = float(CBVmod.cal(mask.copy(), vol, {"gv": ca, "time": t},
                           None)[0, 0, 0]) * 100.0
    true = flow * B.discrete_transit_time(t, mtt) / 60.0
    assert est == pytest.approx(true, rel=0.01)


def test_short_acquisition_truncates_cbv_not_the_estimator():
    """A 64 s series cannot contain a 14 s residue's full integral."""
    from perfusion_analysis_toolbox.lib.ParamsCalculator import cbv as CBVmod
    out = {}
    for nT in (42, 150):
        t = np.arange(nT) * TR
        ca = B.gamma_aif(t)
        C = B.tissue_curve(ca, t, 50.0, 14.0, 0.0)
        est = float(CBVmod.cal(np.ones((1, 1, 1), bool),
                               C.reshape(1, 1, 1, nT),
                               {"gv": ca, "time": t}, None)[0, 0, 0]) * 100.0
        out[nT] = est
    assert out[42] < out[150]
    assert out[42] / out[150] > 0.9


def test_residue_models_have_the_mean_transit_time_they_claim():
    t = np.linspace(0, 200, 20001)
    for model in ("exponential", "box", "gamma"):
        r = B.residue(t, 7.0, 0.0, model)
        assert np.trapezoid(r, t) == pytest.approx(7.0, rel=0.02)
        assert r.max() == pytest.approx(1.0, rel=1e-6)


def test_phantom_true_core_exists_at_the_clinical_threshold():
    """
    A phantom whose true core sits above rCBF 0.30 measures nothing about
    core segmentation at 0.30.
    """
    from tools.numaudit import phantom as P
    spec = P.Spec("t", P.DEV_TISSUE, nT=30, noise_hu=0.0, shape=(1, 48, 48),
                  core_radius=7, penumbra_radius=12)
    _, brain, labels, truth, _, _ = P.build(spec)
    r = P.rel(truth["cbf"], brain)
    assert float(np.median(r[labels == 4])) < 0.30
    assert 0.30 < float(np.median(r[labels == 3])) < 0.70
