"""
Processing settings for the perfusion calculator.

The calculator used to take an `argparse.Namespace`, which tied the library to
the command line: anything calling it from another pipeline had to fabricate a
Namespace and know which attributes were read. `PerfusionSettings` is the same
information as a plain dataclass with defaults, so library callers construct it
directly and the CLI merely fills it in.

Defaults are the configuration validated on the 79-study cohort, so
`PerfusionSettings()` reproduces the published behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any


@dataclass
class PerfusionSettings:
    # --- reference images -------------------------------------------------
    # Source of geometry (spacing, origin, direction) and of timing. A caller
    # working purely in memory leaves both None, states `tr`, and optionally
    # gives `voxel_spacing`; writing NIfTIs needs them, computing maps does
    # not.
    image_path: str | None = None
    mask_path: str | None = None

    voxel_spacing: tuple[float, float, float] | None = None
    """
    Voxel size in mm as (x, y, z), for in-memory callers with no reference
    image. Sets the in-plane smoothing scale and the motion-correction grid.
    Ignored when image_path/mask_path are given, since the headers are then
    authoritative.
    """

    # --- timing -----------------------------------------------------------
    tr: float | None = None
    """Frame interval in seconds. None measures it from the image header."""

    # --- motion -----------------------------------------------------------
    motion_correction: bool = True

    # --- arterial input function -----------------------------------------
    aif_mode: str = "voxel"
    """
    'voxel' scores individual voxels; 'region' requires connected components;
    'cluster' groups gated curves by shape with k-means and keeps the most
    arterial group, which needs no scoring weights at all.
    """

    aif_winner: str = "earliest_t0"
    """
    Which passing candidate becomes the AIF.

    'earliest_t0' takes the smallest fitted bolus onset among roughly thirty
    candidates. That is the minimum of an order statistic over noisy fits, so
    it tracks the left tail of the fitting error rather than the true onset,
    and on this cohort it lands systematically early: sweeping a synthetic
    delay, 68 of 81 studies agreed better with the commercial reference once
    the bolus was moved 1-3 s later.

    'medoid' takes the candidate closest in peak-normalised shape to all the
    others -- a central statistic instead of an extreme one, still a real
    voxel. 'robust' peak-aligns the passing candidates, takes a trimmed mean
    and re-fits the gamma-variate to the aggregate.

    The weakest rule is still the default because the published cohort
    numbers were produced with it; changing it silently would invalidate
    every stored result. Note also that the timing error it causes is
    absorbed by relative-threshold core masks once the threshold is
    recalibrated, so the case for changing it rests on Tmax, which has no
    recalibratable threshold, and on the rule being defensible.
    """

    aif_mask: Any = None
    """
    Optional arterial mask constraining where the AIF is taken from -- a path,
    or an array in (Z, Y, X). Not used by the shipped configuration, which
    restricts the AIF search to the per-scan intensity-derived vessel mask
    passed as `vessels`.

    An anatomical (deep-learning) vessel segmentation supplied here improved
    agreement by +0.068 Dice [+0.044, +0.095] on 74 studies -- but only when
    both arms were read at the inherited rCBF < 0.30. At each arm's own best
    threshold the difference is +0.010 [-0.002, +0.027], better in 38 of 74,
    i.e. indistinguishable from nothing.

    The reason is the same one that makes an uncalibrated Dice misleading
    everywhere else in this pipeline: the anatomical mask yields a larger core
    (52.3 mL against 36.9 mL, +13.0 mL paired), which happens to sit closer to
    the reference at a threshold that is too low for this estimator. Moving the
    AIF and raising the threshold are the same intervention reached by
    different routes, and only one of them survives recalibration.

    An atlas-based arterial mask was tried and removed: warped onto a patient
    it captured 13% of that scan's own arterial voxels, because inter-subject
    vascular variability defeats a global transform.
    """

    aif_shape: tuple[float, float] | None = None
    """
    Replace the fitted gamma-variate shape (alpha, beta) with fixed values,
    preserving this study's own peak time and peak amplitude.

    This exists to test a specific claim rather than to improve a result.
    Deconvolution is linear in the AIF, so a multiplicative error in it
    cancels exactly when CBF is normalised to its own brain median -- which
    means AIF amplitude, partial-volume scaling and the haematocrit constants
    cannot move a relative-threshold core mask. What survives normalisation is
    the curve's *shape* and its *timing*. Setting this substitutes a common
    shape for every study while holding timing and scale fixed, so any change
    in the result is attributable to shape alone.

    If a cohort's agreement is unchanged under a single shared shape, then AIF
    selection is not the lever it is usually assumed to be, and the finding is
    worth more than the tuning it replaces.
    """

    aif_time_shift_s: float = 0.0
    """
    Move the AIF bolus peak this many seconds later, keeping its fitted
    shape. Negative moves it earlier.

    Timing is the one AIF property measured to still matter: substituting a
    cohort-wide *shape* for every study cost nothing on 58 studies, while
    additionally fixing the *timing* cost 0.037 Dice. This exists to sweep
    that sensitivity and bound it -- the best achievable Dice over a range of
    shifts is an oracle ceiling on what any improvement to AIF timing
    estimation could ever be worth.

    It also tests the deconvolution side of the same question. The plain
    Toeplitz form encodes absolute lag and is delay-sensitive by
    construction; the block-circulant form is specifically designed not to
    be. If the sensitivity measured here flattens under `osvd`, then AIF
    timing is not a property of the data that needs better estimation, it is
    an artefact of the deconvolution the pipeline currently defaults to.
    """

    aif_peak_lead_s: float | None = None
    """
    With `aif_shape`, also place the bolus peak this many seconds ahead of the
    parenchymal peak instead of where this study's own fit put it.

    `aif_shape` alone isolates shape; this additionally fixes timing, giving a
    fully canonical input function whose only per-study input is the
    parenchymal reference. It is the stronger form of the same test.
    """

    aif_fit_resharpen: bool = True
    """
    Apply the gamma-variate fit's peak weighting once rather than twice.

    The callers in `aif.py` build the least-squares weights and sharpen them
    around the peak, and `fitGV_peak1` then sharpens the array it was handed
    again. The residual is divided by the weights, so the peak sample ends up
    weighted 100:1 against the tail instead of 10:1, and the frame before the
    peak gets five times the influence of the frame after it -- an asymmetry
    nothing asked for. The tail is what determines beta, and beta is AIF
    shape, which survives relative-CBF normalisation when amplitude does not.

    True is the shipped behaviour and the default, so stored results stay
    reproducible. False applies the weighting once.
    """

    aif_gate_final_fit: bool = False
    """
    Hold the shipped AIF to the same degeneracy gate its candidates passed.

    Candidate fits whose shape parameters sit on a bound are rejected as
    degenerate. In `robust` mode the surviving candidates are then averaged
    and re-fitted, and that final fit is clipped back into range with no
    further check -- so a study can ship an AIF with alpha at exactly 15.0
    and beta at exactly 0.3, which is the edge of the feasible set rather
    than a gamma-variate. Ten of 81 studies in this cohort do, nine of them
    reported not suspect, and they are the same studies whose absolute CBF
    and CBV sit furthest from the reference.

    True falls back to the medoid candidate in that case. Default False,
    because turning it on changes the AIF for those ten studies and every
    stored result with it.
    """

    aif_fit_method: str = "legacy"
    """
    How the final aggregate arterial curve is fitted.

    'legacy' is the shipped path: a four-parameter `A * x**alpha *
    exp(-x/beta)` fit, two alternating refinement passes, then a clip of
    alpha and beta back into their physiological range.

    That clip is the defect. It is the last operation before the curve
    ships, and it moves two of four coupled parameters while leaving the
    amplitude that compensates for them untouched. On `sub-14308f9be0` the
    fit before the clip matches the measured aggregate in peak height --
    355.9 HU against a measured 353.9 -- at alpha = 25.3, beta = 0.192,
    though it is already far too narrow in area by then; the clip moves
    alpha by 41% and beta by 56%, and the curve that ships peaks at
    0.35 HU. CBF is inversely proportional to that amplitude.

    'profiled' fits the peak-normalised form `A * r**alpha *
    exp(alpha*(1-r))`, r = (t-t0)/(tp-t0), in which `A` is the peak height
    in HU, `tp` the time to peak and `t0` the onset -- three quantities with
    independent meanings, each boundable from the acquisition, none of which
    changes what the others mean when it is clipped. The amplitude is solved
    in closed form for each trial shape rather than searched for, which
    removes the amplitude-shape ridge the alternating scheme walks along,
    and the optimiser is started from a deterministic grid read off the
    measured curve. See `lib.ParamsCalculator.aif_fit`.

    Default 'legacy', so `PerfusionSettings()` still reproduces the
    manuscript.
    """

    aif_final_qc: bool = False
    """
    Run the quality-control battery on the final aggregate AIF and record it.

    Seven checks: numerical validity, parameter-bound saturation,
    fitted-to-measured peak ratio, fitted-to-measured first-pass integral
    ratio, onset and peak timing consistency, normalised residual, and
    whether the acquisition sampled enough of the first pass for the fit to
    mean anything. Two of them are the criteria the individual candidates
    are already held to in `aif._fit_aif_global`, applied to the aggregate
    that actually ships; the rest are proposed engineering criteria,
    documented with their justification in `aif_fit`.

    On its own this only records. Substitution is `aif_fallback`'s job, so
    the gate can be measured over a cohort without changing any result.
    """

    aif_fallback: str = "none"
    """
    What to do when the final aggregate AIF fails quality control.

    'none'          -- nothing; the failing curve ships, as it does now.
    'medoid'        -- the shipped `aif_gate_final_fit` behaviour, kept
                       under its own name: fall back to the medoid
                       candidate, which did pass the candidate gate.
    'measured'      -- fall back to the measured aggregate, baseline-
                       corrected, lightly smoothed and clipped at zero.
    'hierarchical'  -- accept the standard fit if it passes; otherwise a
                       constrained deterministic refit; otherwise the
                       measured aggregate; otherwise flag the examination
                       and ship the best curve available with the flag set.

    Requires `aif_final_qc`. Default 'none'.
    """

    aif_consistency: bool = False
    """
    Use one arterial curve for both deconvolution and the volume integral.

    `cbv.cal` divides by `AIF['gv']` while the deconvolution may have been
    given a different curve -- `aif_curve_source='measured'` replaces the
    curve for deconvolution only, so CBF and CBV are computed against
    different arterial inputs and MTT = CBV/CBF inherits the mismatch.

    True makes the curve chosen for deconvolution the curve CBV divides by.
    Default False, because the stored exploratory arms that used
    `aif_curve_source='measured'` were run with the mismatch in place and
    changing it silently would make them incomparable.
    """

    aif_curve_source: str = "fitted"
    """
    Which arterial curve the deconvolution is run against.

    'fitted' uses the gamma-variate, which is the shipped behaviour: it is
    smooth, and it excludes recirculation by construction, so the residue
    function it recovers describes the first pass. 'measured' uses the
    aggregated arterial curve the fit was made to. The fit is a model of the
    data and the data is not noise-free, so neither is obviously right --
    what the fit buys in smoothness it pays for in whatever the model cannot
    represent, and a gamma-variate cannot represent a shoulder.

    Independent of `cbv_integration`, which asks the same question of the
    volume integral; each can be read on its own.
    """

    # --- conditioning before deconvolution --------------------------------
    denoise_method: str = "gaussian"
    """'gaussian' | 'temporal' | 'curvature' | 'tips' | 'none'; combine with '+'."""

    smooth_fwhm: float = 4.0
    tips_radius: int = 3
    tips_h: float = 10.0
    temporal_sigma: float = 1.0
    curvature_iterations: int = 5

    # --- deconvolution ----------------------------------------------------
    deconv_method: str = "svd"
    """'svd' | 'osvd' | 'osvd_oi' | 'bayes'."""

    svd_frac: float = 0.20
    max_delay_s: float = 16.0

    tmax_reference: bool = True
    """
    Re-reference Tmax so normal tissue reads ~0 before writing it.

    Raw Tmax inherits the AIF's own delay, so the fraction of brain past the
    clinical 6s threshold moved from 9% to 90% across seven cohort scans
    purely with AIF timing. Referencing narrowed that to 9-23%. Turn off only
    to reproduce an unreferenced run.
    """

    # --- Bayesian estimator ----------------------------------------------
    bayes_spatial: float = 0.0
    bayes_prior_weight: float = 1.0

    mtt_source: str = "central_volume"
    """
    Where MTT comes from.

    'central_volume' is CBV / CBF, which is the shipped behaviour and is the
    central volume theorem written directly. It is exact in principle and
    carries both maps' errors in practice: on this cohort CBF correlates with
    the reference at r = 0.83 and CBV at 0.89, while their quotient manages
    0.36, and the quotient also inherits the volume integral's window
    asymmetry undivided.

    'residue_area' reads it off the residue function the deconvolution has
    already produced -- the area under R divided by its height -- so it never
    touches CBV. Block-circulant deconvolution only; the Toeplitz form
    truncates the residue of a late-filling voxel, which is the error this is
    meant to avoid.
    """

    # --- CBV integral -----------------------------------------------------
    cbv_integration: str = "full"
    """
    Which part of each curve the volume integral uses.

    CBV is the ratio of two areas, and the shipped rule does not take them
    over the same thing. The numerator is the *measured* tissue curve over
    the whole acquisition, so it contains recirculation; the denominator is
    the *fitted* gamma-variate AIF, which excludes recirculation by
    construction. Across this cohort the full-curve to first-pass area ratio
    is 1.51, and measured CBV runs 1.78x the commercial reference -- the same
    direction and most of the magnitude. MTT inherits it undivided.

    'full'        -- the shipped behaviour; kept as the default so stored
                     results stay reproducible.
    'first_pass'  -- truncate the tissue integral at the trough between the
                     first pass and recirculation, located on the brain-mean
                     curve. Both sides are then first-pass quantities.
    'measured_aif'-- divide by the measured AIF over the same window instead
                     of its gamma-variate fit. Both sides then contain
                     recirculation. The other way to make the two agree, and
                     the one with no free parameter.

    The two corrections bracket the question rather than competing: if they
    move CBV by similar amounts the asymmetry is the cause, and if they do
    not, something else is.
    """

    # --- map post-processing ----------------------------------------------
    #
    # Everything below turns a map into a usable quantity, and all of it used
    # to be either absent or hard-coded in an evaluation script. These are the
    # levers a comparison against another pipeline, or against an outcome,
    # has to be able to state. Every default reproduces the previous
    # behaviour exactly, so turning none of them on changes nothing.
    #
    # A warning that belongs here rather than in a commit message: these are
    # the parameters most easily tuned until a cohort agrees with whichever
    # reference it is being scored against. A value chosen that way is a fit
    # to that reference and does not transfer to another pipeline, to another
    # scanner, or to an outcome endpoint. Pick them on physiological grounds,
    # report the value, and keep any reference-optimal setting as a separate
    # named configuration rather than folding it into the default.

    mtt_cbf_floor: float = 0.0
    """
    Denominator floor for MTT, in mL/100 g/min. 0.0 keeps the shipped 1e-6
    s^-1 guard, which is 0.006 mL/100 g/min and therefore not a floor at all.
    Voxels below the floor are left at zero rather than given a value.

    See `mtt.cal` for why this matters: the quotient's noise amplification is
    entirely a small-denominator problem, and the shipped guard sits four
    orders of magnitude below normal grey matter.
    """

    mtt_clamp_s: float = 0.0
    """
    Upper bound on MTT in seconds; 0.0 disables. Blunter than a floor, and
    it keeps the voxel instead of discarding it. Observed MTT on this cohort
    reaches 10^5 s against a reference whose maximum is 69 s.
    """

    mtt_presmooth_mm: float = 0.0
    """
    Gaussian FWHM applied to CBV and CBF before dividing; 0.0 disables.

    Distinct from `smooth_fwhm`, which conditions the 4-D series before
    deconvolution. This one addresses the division specifically: the ratio of
    two smoothed maps is better conditioned than the smoothed ratio, because
    the division never sees the noise it would otherwise amplify.
    """

    core_threshold: float = 0.30
    """
    Relative-CBF cut defining the core, for `core.core_mask`.

    0.30 is the inherited literature value, kept as the default because
    reference cores are built at it. It is not this pipeline's best cut:
    leave-one-out calibration on the 79-study cohort selects 0.500,
    unanimously across all 79 folds, and across five processing arms. Scoring
    at 0.30 against a reference also built at 0.30 is a fair comparison;
    using 0.30 to produce a core volume on its own is not.
    """

    core_min_volume_mL: float = 0.0
    """
    Connected components smaller than this are dropped from the core mask;
    0.0 keeps every voxel, which is the previous behaviour and means an
    isolated sub-threshold voxel counts as infarct. The pipeline over-calls
    core in 16 of the 21 studies that disagree with the reference on a
    volume threshold, which is the asymmetry this is meant to address.
    """

    core_closing_iterations: int = 0
    """
    Binary closing passes applied to the core mask before the size filter;
    0 disables. Closing runs first so that it cannot glue already-rejected
    speckle back onto a surviving component.
    """

    core_connectivity: int = 1
    """
    1 for face-adjacency (6-neighbour), 3 for full 26-neighbour, when
    labelling components for `core_min_volume_mL`. Face-adjacency is the
    conservative choice: under 26-neighbour two clusters touching at a single
    corner are one component, so the size filter stops rejecting speckle that
    happens to lie diagonally beside a real lesion.
    """

    # --- physical constants ----------------------------------------------
    rho: float = 1.0
    """Brain tissue density, g/mL."""
    kh: float = 1.0
    """Haematocrit correction factor."""

    @classmethod
    def from_namespace(cls, ns) -> "PerfusionSettings":
        """Build from an argparse.Namespace, ignoring unrelated attributes."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in vars(ns).items() if k in known})

    def replace(self, **kw) -> "PerfusionSettings":
        """A copy with some fields changed -- settings stay immutable in use."""
        known = {f.name for f in fields(self)}
        unknown = set(kw) - known
        if unknown:
            raise TypeError(f"unknown setting(s): {sorted(unknown)}")
        return PerfusionSettings(**{**vars(self), **kw})
