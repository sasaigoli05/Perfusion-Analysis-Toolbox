"""
The agreement statistics, checked against hand-computed values.

These numbers end up in a manuscript, so each one is verified against a case
small enough to work out on paper rather than against another library that
would have to be trusted in turn.

The case that matters most is a constant offset. Correlation cannot see it;
ICC(2,1) absolute agreement and CCC both must. Several tests below exist only
to pin that behaviour, because a silent switch to the consistency form of the
ICC would score a systematically biased pipeline as perfect.
"""

import numpy as np
import pytest

from tools.cohort import agreement as ag


# --------------------------------------------------------------------------
# scalar agreement
# --------------------------------------------------------------------------

def test_identical_measurements_agree_perfectly():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert ag.icc21_absolute(x, x) == pytest.approx(1.0)
    assert ag.ccc(x, x) == pytest.approx(1.0)
    assert ag.mae(x, x) == pytest.approx(0.0)
    assert ag.rmse(x, x) == pytest.approx(0.0)


def test_constant_offset_is_penalised_not_ignored():
    """
    a and b track each other exactly but b reads one unit high.

    Pearson r is 1.0 here. Worked by hand for n=5, k=2:
      MS_rows = 5, MS_cols = 2.5, MS_err = 0
      ICC = (5 - 0) / (5 + 0 + 2*(2.5 - 0)/5) = 5/6
    and for CCC, with population variances 2 and covariance 2:
      2*2 / (2 + 2 + 1**2) = 0.8
    """
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = a + 1.0
    assert np.corrcoef(a, b)[0, 1] == pytest.approx(1.0)
    assert ag.icc21_absolute(a, b) == pytest.approx(5.0 / 6.0, abs=1e-12)
    assert ag.ccc(a, b) == pytest.approx(0.8, abs=1e-12)


def test_offset_grows_and_agreement_falls():
    a = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    scores = [ag.ccc(a, a + k) for k in (0.0, 5.0, 20.0, 100.0)]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[-1]


def test_error_metrics_are_in_input_units():
    a = np.array([0.0, 0.0, 0.0, 0.0])
    b = np.array([3.0, -3.0, 3.0, -3.0])
    assert ag.mae(a, b) == pytest.approx(3.0)
    assert ag.rmse(a, b) == pytest.approx(3.0)
    # RMSE exceeds MAE whenever the errors are uneven.
    c = np.array([0.0, 0.0, 0.0, 12.0])
    assert ag.rmse(a, c) > ag.mae(a, c)


def test_non_finite_pairs_are_dropped_not_propagated():
    a = np.array([1.0, 2.0, np.nan, 4.0])
    b = np.array([1.0, 2.0, 3.0, np.inf])
    assert ag.mae(a, b) == pytest.approx(0.0)
    assert ag.bland_altman(a, b)["n"] == 2


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="length"):
        ag.mae([1.0, 2.0], [1.0])


def test_too_few_pairs_give_nan_not_a_fabricated_number():
    assert np.isnan(ag.icc21_absolute([1.0, 2.0], [1.0, 2.0]))
    assert np.isnan(ag.ccc([1.0], [1.0]))


# --------------------------------------------------------------------------
# Bland-Altman
# --------------------------------------------------------------------------

def test_bland_altman_separates_spread_from_precision():
    rng = np.random.default_rng(0)
    a = rng.normal(100, 30, 400)
    b = a - 10.0 + rng.normal(0, 5, 400)
    ba = ag.bland_altman(a, b)
    assert ba["bias"] == pytest.approx(10.0, abs=1.0)
    # Limits of agreement describe where differences fall ...
    assert ba["loa_hi"] - ba["loa_lo"] == pytest.approx(2 * 1.96 * ba["sd_diff"])
    # ... and are far wider than the interval on the bias itself.
    assert (ba["loa_hi"] - ba["loa_lo"]) > 5 * (ba["bias_ci_hi"] - ba["bias_ci_lo"])


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------

def test_kappa_is_zero_when_agreement_is_only_chance():
    a = [1, 1, 0, 0]
    b = [1, 0, 1, 0]
    k = ag.cohen_kappa(a, b)
    assert k["percent_agreement"] == pytest.approx(50.0)
    assert k["kappa"] == pytest.approx(0.0)


def test_kappa_exposes_what_percent_agreement_hides():
    """
    An unbalanced cohort where both methods almost always say 'no'.

    Percent agreement is high because the negative class dominates; kappa is
    not, because almost none of that agreement is informative. This is the
    reason eligibility concordance cannot be reported as a bare percentage.
    """
    a = [0] * 90 + [1] * 10
    b = [0] * 95 + [1] * 5
    k = ag.cohen_kappa(a, b)
    # Hand-computed: p_o = 0.95, p_e = (10*5 + 90*95)/100**2 = 0.86,
    # so kappa = 0.09/0.14 = 0.643.
    assert k["percent_agreement"] == pytest.approx(95.0)
    assert k["kappa"] == pytest.approx(0.643, abs=1e-3)
    # "95% concordance" reads as near-interchangeable; kappa says moderate.
    assert k["kappa"] < k["percent_agreement"] / 100.0 - 0.25


def test_kappa_cells_show_the_direction_of_disagreement():
    a = [1, 1, 1, 0]
    b = [0, 0, 1, 0]
    k = ag.cohen_kappa(a, b)
    assert (k["n11"], k["n10"], k["n01"], k["n00"]) == (1, 2, 0, 1)
    assert k["n"] == 4


def test_perfect_classification_agreement():
    a = [1, 0, 1, 1, 0]
    assert ag.cohen_kappa(a, a)["kappa"] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# spatial
# --------------------------------------------------------------------------

def _cube(shape=(20, 20, 20), lo=5, hi=12, offset=(0, 0, 0)):
    m = np.zeros(shape, dtype=bool)
    sl = tuple(slice(lo + o, hi + o) for o in offset)
    m[sl] = True
    return m


def test_jaccard_matches_hand_count():
    a = np.zeros((4, 4, 4), dtype=bool)
    b = np.zeros((4, 4, 4), dtype=bool)
    a[0, 0, :2] = True            # 2 voxels
    b[0, 0, 1:3] = True           # 2 voxels, 1 shared
    assert ag.jaccard(a, b) == pytest.approx(1.0 / 3.0)


def test_jaccard_of_empty_masks_is_undefined():
    z = np.zeros((4, 4, 4), dtype=bool)
    assert np.isnan(ag.jaccard(z, z))


def test_identical_masks_have_zero_surface_distance():
    c = _cube()
    d = ag.surface_distances(c, c, spacing=(1.0, 1.0, 1.0))
    assert d["msd_mm"] == pytest.approx(0.0)
    assert d["hd95_mm"] == pytest.approx(0.0)
    assert d["n_surface_a"] == d["n_surface_b"] > 0


def test_surface_distance_scales_with_voxel_spacing():
    """Distances are millimetres, so doubling the spacing doubles them."""
    a = _cube()
    b = _cube(offset=(2, 0, 0))
    d1 = ag.surface_distances(a, b, spacing=(1.0, 1.0, 1.0))
    d2 = ag.surface_distances(a, b, spacing=(2.0, 2.0, 2.0))
    assert d2["msd_mm"] == pytest.approx(2.0 * d1["msd_mm"], rel=1e-9)
    assert d2["hd95_mm"] == pytest.approx(2.0 * d1["hd95_mm"], rel=1e-9)


def test_surface_distance_grows_with_displacement():
    a = _cube()
    msd = [ag.surface_distances(a, _cube(offset=(k, 0, 0)))["msd_mm"]
           for k in (0, 1, 3, 6)]
    assert msd == sorted(msd)
    assert msd[-1] > msd[0]


def test_sparse_speckle_escapes_both_dice_and_hd95():
    """
    Sparse speckle is invisible to overlap AND to the 95th percentile.

    Two masks share a compact lesion; one also carries four scattered voxels
    far away, which is what the reference core masks in this cohort actually
    look like. Overlap barely moves, as expected. But the 95th percentile is
    a robust statistic by design, and four stray voxels against a surface of
    several hundred sit well inside the trimmed 5%, so HD95 stays at zero
    too.

    This is the metric behaving correctly, not a defect -- but it means HD95
    alone cannot be cited as evidence that scattered reference voxels were
    looked for. The maximum is what detects them, so both are reported and
    the pair is what gets interpreted.
    """
    base = _cube(shape=(40, 40, 40), lo=5, hi=15)
    speckled = base.copy()
    for z, y, x in ((35, 35, 35), (34, 5, 36), (36, 34, 4), (5, 35, 34)):
        speckled[z, y, x] = True

    assert ag.jaccard(base, speckled) > 0.99        # overlap: "the same"

    d = ag.surface_distances(base, speckled)
    assert d["hd95_mm"] == pytest.approx(0.0)       # trimmed away
    assert d["hd_max_mm"] > 20.0                    # only the max sees it


def test_systematic_boundary_disagreement_does_move_hd95():
    """The complement: a rind of disagreement is what HD95 is built to catch."""
    a = _cube(shape=(40, 40, 40), lo=10, hi=20)
    b = _cube(shape=(40, 40, 40), lo=10, hi=24)      # same corner, larger
    d = ag.surface_distances(a, b)
    assert d["hd95_mm"] > 2.0
    assert d["msd_mm"] > 0.5


def test_empty_mask_gives_nan_rather_than_a_misleading_zero():
    a = _cube()
    z = np.zeros_like(a)
    d = ag.surface_distances(a, z)
    assert np.isnan(d["msd_mm"]) and np.isnan(d["hd95_mm"])


# --------------------------------------------------------------------------
# intervals
# --------------------------------------------------------------------------

def test_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(1)
    v = rng.normal(0.5, 0.1, 80)
    ci = ag.bootstrap_ci(v, seed=1)
    assert ci["ci_lo"] < ci["estimate"] < ci["ci_hi"]
    assert ci["n"] == 80


def test_bootstrap_interval_is_reproducible():
    v = np.linspace(0, 1, 50)
    assert ag.bootstrap_ci(v, seed=7) == ag.bootstrap_ci(v, seed=7)


def test_paired_bootstrap_counts_and_signs_the_difference():
    a = np.array([0.5, 0.6, 0.7, 0.8])
    b = a - 0.1
    d = ag.paired_bootstrap_diff(a, b, seed=0)
    assert d["estimate"] == pytest.approx(0.1)
    assert d["n_better"] == 4
    assert d["ci_lo"] > 0.0


def test_paired_bootstrap_is_not_fooled_by_a_wash():
    a = np.array([0.5, 0.6, 0.7, 0.8, 0.4, 0.9])
    b = np.array([0.6, 0.5, 0.8, 0.7, 0.5, 0.8])
    d = ag.paired_bootstrap_diff(a, b, seed=0)
    assert d["ci_lo"] < 0.0 < d["ci_hi"]
