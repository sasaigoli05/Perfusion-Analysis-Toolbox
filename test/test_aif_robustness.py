"""
The arterial stage must flag a study it cannot process, not abandon it.

A fallback hierarchy whose fourth level is "flag this examination" is only
worth having if execution reaches level four. An exception raised in
candidate selection never does: it strands the examination, and in a batch
it strands whatever was running beside it.

These drive `DSC_aif` with inputs that have no arterial curve in them at
all and assert that each one produces a flagged result rather than a
traceback. Seven of them raised before the guards were added, all with
`zero-size array to reduction operation maximum`, which names numpy rather
than the data.

Two inputs are still expected to raise, and should: an empty brain mask and
a single-frame series are not perfusion studies, and the errors name that.

Every case here runs with `final_qc=True, fallback="hierarchical"`. With no
fallback configured the shipped behaviour is deliberately unchanged, which
the last test pins.
"""
import contextlib
import io

import numpy as np
import pytest

from perfusion_analysis_toolbox.lib.ParamsCalculator import aif as A
from perfusion_analysis_toolbox.lib.ParamsCalculator import aif_fit as F

TR = 1.53
NT = 30
SHAPE = (2, 20, 20)


def _masks():
    brain = np.zeros(SHAPE, bool)
    brain[:, 4:16, 4:16] = True
    vessels = np.zeros(SHAPE, bool)
    vessels[:, 8:12, 8:12] = True
    return brain, vessels


def _healthy(nT=NT):
    """An arterial curve in the vessels, delayed parenchyma everywhere else."""
    brain, vessels = _masks()
    t = np.arange(nT) * TR
    conc = np.zeros(SHAPE + (nT,))
    conc[brain] = F.gamma_variate(t, 8.0, 18.0, 5.0, 16.0)
    conc[vessels] = F.gamma_variate(t, 6.0, 14.0, 5.0, 300.0)
    return conc, brain, vessels


def _run(conc, brain, vessels, **kw):
    """Defaults the caller may override -- including `mode` and `winner`."""
    opts = dict(final_qc=True, fallback="hierarchical", mode="voxel",
                winner="robust")
    opts.update(kw)
    with contextlib.redirect_stdout(io.StringIO()):
        return A.DSC_aif(brain, conc, vessels, savepath=None, TR=TR, **opts)


# ---------------------------------------------------------------------------
# the control: a study with an arterial curve in it must not be flagged
# ---------------------------------------------------------------------------

def test_a_healthy_study_passes_cleanly():
    out = _run(*_healthy())
    pd = out["params"]
    assert pd["aif_final_method"] == "aggregate_fit"
    assert pd["aif_final_flagged"] is False
    assert pd["suspect"] is False, pd["suspect_reasons"]
    assert np.max(out["gv"]) > 100.0


# ---------------------------------------------------------------------------
# inputs with no arterial curve: flagged, never abandoned
# ---------------------------------------------------------------------------

def _flagged(conc, brain, vessels):
    out = _run(conc, brain, vessels)
    pd = out["params"]
    assert pd["aif_final_flagged"] is True, pd["aif_final_method"]
    assert pd["suspect"] is True
    assert np.isfinite(np.asarray(out["gv"], float)).all()
    return out


def test_all_zero_concentration_is_flagged():
    brain, vessels = _masks()
    _flagged(np.zeros(SHAPE + (NT,)), brain, vessels)


def test_all_nan_inside_the_brain_is_flagged():
    conc, brain, vessels = _healthy()
    conc[brain] = np.nan
    _flagged(conc, brain, vessels)


def test_infinite_vessel_curves_are_flagged():
    conc, brain, vessels = _healthy()
    conc[vessels] = np.inf
    _flagged(conc, brain, vessels)


def test_an_entirely_negative_series_is_flagged():
    conc, brain, vessels = _healthy()
    rng = np.random.default_rng(0)
    conc[brain] = -np.abs(rng.normal(0.0, 50.0, (int(brain.sum()), NT)))
    _flagged(conc, brain, vessels)


def test_pure_noise_with_no_bolus_is_flagged():
    brain, vessels = _masks()
    rng = np.random.default_rng(1)
    conc = np.zeros(SHAPE + (NT,))
    conc[brain] = rng.normal(0.0, 3.0, (int(brain.sum()), NT))
    _flagged(conc, brain, vessels)


def test_a_two_frame_series_is_flagged():
    conc, brain, vessels = _healthy()
    _flagged(conc[..., :2].copy(), brain, vessels)


def test_an_empty_vessel_mask_still_produces_a_verdict():
    """
    Vessel segmentation returning nothing is a selection failure, not a
    crash: the scorer falls back to the whole brain, finds no artery in a
    volume that has none outside the vessels, and the examination is
    flagged.
    """
    conc, brain, vessels = _healthy()
    conc[vessels] = conc[brain & ~vessels][0]      # remove the artery
    out = _run(conc, brain, np.zeros(SHAPE, bool))
    assert out["params"]["aif_final_flagged"] is True


# ---------------------------------------------------------------------------
# inputs that are not perfusion studies: raise, with a message that says so
# ---------------------------------------------------------------------------

def test_an_empty_brain_mask_raises_with_a_named_reason():
    conc, _, vessels = _healthy()
    with pytest.raises(ValueError, match="no parenchyma"):
        _run(conc, np.zeros(SHAPE, bool), vessels)


def test_a_single_frame_series_raises_with_a_named_reason():
    conc, brain, vessels = _healthy()
    with pytest.raises(ValueError, match="no parenchyma"):
        _run(conc[..., :1].copy(), brain, vessels)


# ---------------------------------------------------------------------------
# the shipped behaviour is unchanged when no fallback is configured
# ---------------------------------------------------------------------------

def test_without_a_fallback_the_shipped_exception_is_preserved():
    brain, vessels = _masks()
    with pytest.raises(ValueError, match="No valid AIF candidates"):
        _run(np.zeros(SHAPE + (NT,)), brain, vessels,
             final_qc=False, fallback="none")


def test_non_finite_candidate_samples_are_recorded_not_hidden():
    """
    A NaN that survives candidate selection is replaced and counted.

    Driven through `_fit_aif_global` directly, because a NaN in a vessel
    voxel normally fails the amplitude gate first and the voxel never
    becomes a candidate at all -- which is the right behaviour and the
    reason this needs its own entry point to exercise.
    """
    t = np.arange(NT) * TR
    curves = np.tile(F.gamma_variate(t, 6.0, 14.0, 5.0, 300.0), (6, 1))
    curves[2, 5] = np.nan
    curves[3, 9] = np.inf
    with contextlib.redirect_stdout(io.StringIO()):
        out = A._fit_aif_global([(0, i, 0) for i in range(6)], curves, None,
                                TR, gates={"mode": "test"}, winner="robust",
                                final_qc=True, fallback="hierarchical")
    gates = (out["params"].get("gates") or {})
    assert gates.get("n_nonfinite_samples") == 2
    assert np.isfinite(np.asarray(out["gv"], float)).all()


# ---------------------------------------------------------------------------
# the fallback must work on every selection mode and every winner rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["voxel", "region", "cluster", "hybrid"])
def test_every_selection_mode_flags_rather_than_crashes(mode):
    brain, vessels = _masks()
    out = _run(np.zeros(SHAPE + (NT,)), brain, vessels, mode=mode)
    assert out["params"]["aif_final_flagged"] is True


@pytest.mark.parametrize("mode", ["voxel", "cluster"])
def test_every_selection_mode_passes_a_healthy_study(mode):
    out = _run(*_healthy(), mode=mode)
    assert out["params"]["aif_final_flagged"] is False
    assert np.max(out["gv"]) > 100.0


@pytest.mark.parametrize("winner", ["earliest_t0", "medoid", "robust"])
def test_every_winner_rule_reaches_the_hierarchy(winner):
    """
    The hierarchy is not specific to the `robust` aggregate.

    `earliest_t0` and `medoid` ship a single observed candidate curve
    rather than an aggregate, and the quality gate has to judge that curve
    the same way. Checked in both directions so a pass is not just an
    everything-flags result.
    """
    brain, vessels = _masks()
    flagged = _run(np.zeros(SHAPE + (NT,)), brain, vessels, winner=winner)
    assert flagged["params"]["aif_final_flagged"] is True
    healthy = _run(*_healthy(), winner=winner)
    assert healthy["params"]["aif_final_flagged"] is False


def test_an_empty_external_arterial_mask_falls_back_and_says_so():
    conc, brain, vessels = _healthy()
    out = _run(conc, brain, vessels, aif_mask=np.zeros(SHAPE, bool))
    pd = out["params"]
    assert pd["used_fallback"] is True
    assert "fallback from external_mask" in pd["aif_selection"]
    assert pd["aif_final_flagged"] is False
