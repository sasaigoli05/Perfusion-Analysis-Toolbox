"""
Deterministic gamma-variate fitting and final-AIF quality control.

Why this module exists
----------------------
The arterial curve the pipeline deconvolves against is produced by
`aif._select_winner`, which averages the candidates that passed the
candidate gate, re-fits a gamma-variate to the aggregate, and clips the two
shape parameters back into their physiological range. The clip is the last
operation before the curve ships, and it is applied to two of four coupled
parameters while leaving the amplitude that compensates for them untouched.

Measured on `sub-14308f9be0`, the aggregate fit before the clip reproduces
the measured curve almost exactly -- fitted peak 355.9 HU against a measured
353.9 -- at alpha = 25.30, beta = 0.192. The clip moves alpha to 15.0 and
beta to 0.300, a change of 41% and 56%, and the peak of the curve that
actually ships is **0.35 HU**: three orders of magnitude of amplitude
destroyed by a bound intended to keep the shape plausible. CBF is inversely
proportional to that amplitude, and this study's CBF runs 2380x the
comparator's.

The candidate loop does the same clip forty times without the same
consequence, because each clip is followed by another amplitude re-fit that
restores the peak. The aggregate path has nothing after the clip.

Two changes remove the failure mode rather than detecting it:

**Peak-normalised parameterisation.** The gamma-variate is written

    g(t) = A * r**alpha * exp(alpha * (1 - r)),   r = (t - t0) / (tp - t0)

which equals A exactly at t = tp and is maximal there for every alpha > 0.
`A` is therefore the peak height in Hounsfield units, `tp` the time to peak,
and `t0` the onset -- three quantities that can be read off the measured
curve, bounded from the acquisition, and clipped independently without any
of them changing what the others mean. In the shipped
`A * x**alpha * exp(-x/beta)` form, A is a scale factor whose meaning
depends on alpha through `(tp-t0)**-alpha * exp(alpha)`, which is why
clipping alpha by 41% moves the peak by 1000x. The form is also free of
overflow: `r**alpha * exp(alpha*(1-r))` is `exp(alpha * (ln r + 1 - r))`
and `ln r + 1 - r <= 0` for every r > 0, so the shape never exceeds 1
however large alpha gets.

**Amplitude profiled out.** For fixed (t0, tp, alpha) the optimal A is the
solution of a one-dimensional linear least-squares problem and is written
down rather than searched for. The optimiser then works in three dimensions
on a surface with the amplitude-shape ridge removed -- the ridge the shipped
alternating scheme walks along, trading alpha up and A down by a decade per
pass because `sanitize_bounds` allows exactly a decade per call.

Everything here is deterministic: fixed multi-start grid, no RNG, no
dependence on BLAS thread count.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from numpy import trapezoid
from scipy.optimize import least_squares

# Shape bound. Kept at the shipped value so a fit that would have been
# clipped is still bounded, and so the two parameterisations are compared
# under the same shape constraint rather than under different ones.
ALPHA_RANGE = (1.0, 15.0)

# A parameter within this fraction of its bound counts as saturated. A
# relative tolerance rather than the shipped absolute 1e-3, because the three
# parameters now have different units and ranges.
BOUND_REL_TOL = 1e-3

# Multi-start grid. Deterministic and small: the profiled surface is far
# better behaved than the full four-parameter one, so this is insurance
# against a bad onset estimate rather than a global search.
ALPHA_STARTS = (2.0, 4.0, 6.0, 9.0, 13.0)
ONSET_FRACTIONS = (0.05, 0.10, 0.20)

# ---------------------------------------------------------------------------
# Quality-control thresholds for the FINAL aggregate fit.
#
# Two of these are the criteria the individual candidates are already held to
# in `aif._fit_aif_global`, reapplied to the aggregate that actually ships --
# which is the defect, not a new rule. The rest are proposed engineering
# criteria; each is stated with what it is defending against and what value
# a healthy cohort takes, so a reviewer can disagree with the number without
# having to reverse-engineer the intent.
# ---------------------------------------------------------------------------

# EXISTING CRITERION, reapplied. `aif.PEAK_RATIO_RANGE`, verbatim: a fitted
# peak outside half to twice the measured one means the amplitude has
# collapsed or blown up, and CBF is inversely proportional to it.
PEAK_RATIO_RANGE = (0.5, 2.0)

# PROPOSED. The first-pass area is what sets CBV: CBV = integral(tissue) /
# integral(AIF). The peak ratio does not constrain it -- a fit can match the
# peak and be half the width. The same half-to-twice window is used, for the
# same reason and with no more justification than that it is the interval
# either side of unity that the peak criterion already uses.
INTEGRAL_RATIO_RANGE = (0.5, 2.0)

# PROPOSED. Time to peak, fitted against measured, in frames. The AIF's
# timing enters Tmax directly: a one-frame error is a 1.5-2.1 s Tmax bias on
# this cohort's protocols. Two frames is the loosest value that still
# excludes a fit that has locked onto recirculation instead of the first
# pass.
TTP_TOL_FRAMES = 2.0

# PROPOSED. Root-mean-square residual as a fraction of the measured peak.
# Scale-free, so it is comparable across studies and protocols. On the
# healthy part of this cohort it sits near 0.10; 0.25 is loose enough that
# only a fit which has missed the bolus shape altogether fails it.
NRMSE_MAX = 0.25

# PROPOSED, acquisition-aware. The first pass has to be sampled for the fit
# to mean anything: the peak must be at least this many frames after onset
# and at least this many frames before the end of the series. A bolus that
# peaks in the last frame has no descending limb, so beta -- and therefore
# the area, and therefore CBV -- is extrapolated rather than measured.
MIN_RISE_FRAMES = 1.0
MIN_TAIL_FRAMES = 2.0

# PROPOSED, acquisition-aware, and about the measured curve rather than the
# fit. An arterial first pass lasts seconds: at this cohort's 1.5-2.1 s
# sampling its full width at half maximum is 5-10 frames. A measured
# aggregate that clears half its own peak in one or two contiguous frames is
# a spike -- a motion artefact that swept a bright edge through the
# candidate voxels. `sub-bb34b2acd7` is two frames (209, 416 HU) in a series
# that is otherwise negative; `sub-9617ed7f0a` is three isolated spikes
# alternating with a -59 HU floor.
#
# The gamma-variate fits a spike perfectly well, so every fidelity check in
# this module passes on one. This is the check that does not, and it is a
# statement about the data rather than the fit, so it fails every level of
# the hierarchy alike and flags the examination.
#
# Three is not a physiological number, it is an estimation one: a maximum
# and one sample either side is the least that determines a width at all,
# and the width is what sets the area and therefore CBV. The run must be
# contiguous and must contain the peak -- counting isolated samples anywhere
# in the series is what lets an alternating spike train read as three frames
# wide.
#
# The width is measured on a three-point median-filtered copy, which removes
# single-sample spikes and single-sample dropouts alike. Both matter: a real
# bolus with one noisy frame punched out of its shoulder
# (`sub-5e8f0025f1`, 471 HU then 128 then 334) reads as two frames wide on
# the raw curve, and a two-frame motion spike does not become a bolus under
# the filter. On this cohort the raw rule flags eight examinations and the
# filtered rule flags three, and the three are the three whose curves are
# not boluses at all.
MIN_PEAK_WIDTH_FRAMES = 3


def peak_width_frames(curve, median_filter_width=3):
    """
    Contiguous frames at or above half the peak, through the peak, measured
    after a median filter of the given width (0 or 1 disables it).
    """
    c = np.asarray(curve, float)
    if c.size == 0:
        return 0
    if median_filter_width and median_filter_width > 1 and c.size >= median_filter_width:
        from scipy.ndimage import median_filter as _mf
        c = _mf(c, size=int(median_filter_width), mode="nearest")
    pk = float(np.max(c))
    if not np.isfinite(pk) or pk <= 0:
        return 0
    above = c >= 0.5 * pk
    k = int(np.argmax(c))
    i = k
    while i > 0 and above[i - 1]:
        i -= 1
    j = k
    while j < len(c) - 1 and above[j + 1]:
        j += 1
    return int(j - i + 1)

# Saturations that are not evidence of a failed fit. `t0` at its lower bound
# is the bolus arriving in the first frame; the bound is t = 0, which is
# physics rather than an arbitrary clamp. Everything else counts.
BENIGN_SATURATION = ("t0_at_lower_bound",)

# PROPOSED. Below this peak enhancement the measured arterial curve carries
# too little signal for any deconvolution scale drawn from it to mean
# anything, so an examination whose aggregate never reaches it is flagged
# rather than rescued. Arterial first-pass enhancement in CTP is normally
# 150-500 HU; this is set far below the low end so that only an outright
# selection failure trips it. The cohort's seven "low fitted peak"
# examinations are defined at 20 HU on the *fitted* curve, which is a
# different quantity -- see AIF_ROOT_CAUSE_ANALYSIS.md.
MIN_MEASURED_PEAK_HU = 30.0


# ---------------------------------------------------------------------------


def gamma_variate(t, t0, tp, alpha, A):
    """
    Peak-normalised gamma-variate: `A` is the peak, attained at `tp`.

    Evaluated through the log of the shape so that no intermediate overflows
    for any alpha: the shape is exp(alpha * (log r + 1 - r)) and its
    exponent is non-positive everywhere.
    """
    t = np.asarray(t, float)
    out = np.zeros_like(t)
    d = float(tp) - float(t0)
    if not np.isfinite(d) or d <= 0 or not np.isfinite(alpha) or alpha <= 0:
        return out
    m = t > t0
    if not m.any():
        return out
    r = (t[m] - t0) / d
    with np.errstate(divide="ignore", invalid="ignore"):
        logshape = alpha * (np.log(r) + 1.0 - r)
    out[m] = float(A) * np.exp(np.clip(logshape, -745.0, 0.0))
    return out


def to_legacy_params(t0, tp, alpha, A):
    """
    (t0, tp, alpha, A) -> the shipped (t0, alpha, beta, A_legacy) 4-tuple.

    Stored results, `GVfunction_peak1` and every consumer of
    `aif_params.json` speak the legacy parameterisation, so the conversion is
    part of the contract rather than a convenience. beta = (tp - t0) / alpha
    and A_legacy = A * exp(alpha) / (tp - t0)**alpha, computed in log space
    because both factors overflow double precision well before alpha = 15.
    """
    d = float(tp) - float(t0)
    if d <= 0 or alpha <= 0:
        return np.array([float(t0), float(alpha), np.nan, np.nan])
    beta = d / float(alpha)
    log_A = np.log(max(float(A), 1e-300)) + float(alpha) * (1.0 - np.log(d))
    return np.array([float(t0), float(alpha), float(beta),
                     float(np.exp(np.clip(log_A, -700.0, 700.0)))])


def first_pass_end(curve, tail_frac=0.15):
    """
    Index one past the end of the first pass.

    The gamma-variate models the first pass and nothing else, so comparing
    its area with the measured area over the whole acquisition would hold it
    to recirculation it does not claim to represent.

    Two rules, in order. The curve falling below `tail_frac` of its peak ends
    the first pass cleanly; when it never does -- which is the signature of
    the studies whose arterial curve settles onto a plateau a fifth of its
    peak high -- the first local minimum of a three-point smoothed copy is
    used instead. Smoothing matters: on the raw curve a single noisy sample
    two frames after the peak reads as a minimum and truncates the descending
    limb, which is how a plausible fit acquires an implausible beta.
    """
    c = np.asarray(curve, float)
    if c.size < 3:
        return int(c.size)
    k = int(np.argmax(c))
    pk = float(c[k])
    if pk > 0:
        for j in range(k + 1, len(c)):
            if c[j] < tail_frac * pk:
                return j + 1
    sm = np.convolve(c, np.ones(3) / 3.0, mode="same")
    for j in range(k + 1, len(c) - 1):
        if sm[j] <= sm[j + 1]:
            return j + 1
    return int(len(c))


@dataclass
class FitResult:
    """One gamma-variate fit, in both parameterisations, with its diagnostics."""
    t0: float
    tp: float
    alpha: float
    A: float
    sse: float
    nrmse: float
    peak_ratio: float
    integral_ratio: float
    ttp_err_frames: float
    saturated: list = field(default_factory=list)
    n_starts: int = 0
    converged: bool = True

    @property
    def legacy(self):
        return to_legacy_params(self.t0, self.tp, self.alpha, self.A)

    def curve(self, time):
        return gamma_variate(time, self.t0, self.tp, self.alpha, self.A)

    def as_dict(self):
        d = asdict(self)
        lg = self.legacy
        d.update(legacy_t0=float(lg[0]), legacy_alpha=float(lg[1]),
                 legacy_beta=float(lg[2]), legacy_A=float(lg[3]))
        return d


def _profile_amplitude(shape, data, w):
    """
    Closed-form optimal amplitude for a fixed shape.

    The residual is w * (A * shape - data) and is linear in A, so the
    minimiser is a ratio of two weighted sums. Solving it here rather than
    handing A to the optimiser is what removes the amplitude-shape ridge:
    the shipped alternating scheme walks along that ridge, trading alpha up
    and A down by one decade per pass, and the walk is what carries the fit
    out to alpha = 25 where the clip is waiting.
    """
    num = float(np.sum(w * w * shape * data))
    den = float(np.sum(w * w * shape * shape))
    if den <= 0 or not np.isfinite(num) or not np.isfinite(den):
        return 0.0
    return max(num / den, 0.0)


def fit_gamma_variate(curve, time, weights=None, loss="soft_l1",
                      alpha_range=ALPHA_RANGE, multistart=True):
    """
    Fit one curve, deterministically.

    Parameters
    ----------
    curve, time : the measured arterial curve and its sample times.
    weights : per-sample multiplicative weights on the residual. The default
        is uniform. Note the sign convention is the opposite of `aif.py`'s,
        where the residual is *divided* by its weight array; a weight here is
        an ordinary weight, and the shipped behaviour of weighting the peak
        100:1 against the tail is not reproduced.
    loss : passed to `scipy.optimize.least_squares`. `soft_l1` is the default
        so that one bad frame -- a motion spike that survived the candidate
        gates -- bends the fit rather than setting it.
    multistart : run the deterministic start grid. False uses the single
        measured-curve initialisation, which is what the shipped fitter does.

    The amplitude is profiled out, so the optimiser sees three parameters:
    onset, time-to-peak and sharpness, each with an absolute box bound read
    from the acquisition rather than from the initial guess.
    """
    y = np.asarray(curve, float)
    t = np.asarray(time, float)
    n = y.size
    if n < 4 or not np.isfinite(y).all():
        return None
    w = np.ones(n) if weights is None else np.asarray(weights, float)

    peak_meas = float(np.max(y))
    if not np.isfinite(peak_meas) or peak_meas <= 0:
        return None
    k_meas = int(np.argmax(y))
    tp_meas = float(t[k_meas])
    dt = float(np.median(np.diff(t))) if n > 1 else 1.0
    t_end = float(t[-1])

    # Absolute, acquisition-aware box. Unlike `aif.sanitize_bounds`, which
    # sets the box to [0.1, 10] times the initial guess, none of these
    # depends on where the optimiser happened to start -- so a bound being
    # reached means the data asked for something the acquisition cannot
    # support, not that the guess was poor.
    lo = np.array([0.0, dt, float(alpha_range[0])])
    hi = np.array([max(t_end - dt, dt), max(t_end, 2 * dt),
                   float(alpha_range[1])])

    # Deterministic starts, all read off the measured curve.
    onsets = []
    for frac in ONSET_FRACTIONS:
        idx = np.where(y[:k_meas] <= frac * peak_meas)[0] if k_meas > 0 else []
        onsets.append(float(t[idx[-1]]) if len(idx) else 0.0)
    onsets.append(max(tp_meas - 4.0 * dt, 0.0))
    starts = []
    for t0s in dict.fromkeys(onsets):            # de-duplicated, order kept
        d0 = max(tp_meas - t0s, dt)
        for a0 in (ALPHA_STARTS if multistart else (5.0,)):
            starts.append((t0s, d0, a0))
    if not multistart:
        starts = starts[:1]

    def resid(p):
        t0, d, alpha = p
        shape = gamma_variate(t, t0, t0 + d, alpha, 1.0)
        A = _profile_amplitude(shape, y, w)
        return w * (A * shape - y)

    best, best_cost = None, np.inf
    n_ok = 0
    for s in starts:
        p0 = np.clip(np.array([s[0], s[1], s[2]], float), lo + 1e-9, hi - 1e-9)
        try:
            r = least_squares(resid, p0, bounds=(lo, hi), loss=loss,
                              f_scale=max(0.1 * peak_meas, 1e-6),
                              max_nfev=400, xtol=1e-10, ftol=1e-10,
                              gtol=1e-10)
        except Exception:
            continue
        n_ok += 1
        if r.cost < best_cost:
            best_cost, best = r.cost, r

    if best is None:
        return None

    t0, d, alpha = (float(x) for x in best.x)
    tp = t0 + d
    shape = gamma_variate(t, t0, tp, alpha, 1.0)
    A = _profile_amplitude(shape, y, w)
    gv = A * shape

    sse = float(np.sum((gv - y) ** 2))
    nrmse = float(np.sqrt(np.mean((gv - y) ** 2)) / peak_meas)
    peak_fit = float(np.max(gv)) if np.isfinite(gv).all() else 0.0
    fpe = first_pass_end(y)
    im = float(trapezoid(y[:fpe], t[:fpe]))
    if_ = float(trapezoid(gv[:fpe], t[:fpe]))

    sat = []
    for name, val, l, h in (("t0", t0, lo[0], hi[0]), ("tp_minus_t0", d, lo[1], hi[1]),
                            ("alpha", alpha, lo[2], hi[2])):
        span = max(h - l, 1e-12)
        if val - l <= BOUND_REL_TOL * span:
            sat.append(f"{name}_at_lower_bound")
        elif h - val <= BOUND_REL_TOL * span:
            sat.append(f"{name}_at_upper_bound")

    return FitResult(
        t0=t0, tp=tp, alpha=alpha, A=A, sse=sse, nrmse=nrmse,
        peak_ratio=(peak_fit / peak_meas) if peak_meas > 0 else float("nan"),
        integral_ratio=(if_ / im) if im > 0 else float("nan"),
        ttp_err_frames=abs(tp - tp_meas) / dt if dt > 0 else float("nan"),
        saturated=sat, n_starts=n_ok, converged=bool(best.success),
    )


# ---------------------------------------------------------------------------
# Quality control on the final aggregate
# ---------------------------------------------------------------------------


def qc_final_fit(gv, measured, time, params=None, saturated=None,
                 peak_ratio_range=PEAK_RATIO_RANGE,
                 integral_ratio_range=INTEGRAL_RATIO_RANGE,
                 ttp_tol_frames=TTP_TOL_FRAMES, nrmse_max=NRMSE_MAX,
                 min_rise_frames=MIN_RISE_FRAMES,
                 min_tail_frames=MIN_TAIL_FRAMES,
                 min_peak_width_frames=MIN_PEAK_WIDTH_FRAMES,
                 min_measured_peak_hu=MIN_MEASURED_PEAK_HU):
    """
    Hold the shipped aggregate to the checks its candidates already passed,
    plus the ones the candidate gate has no way to express.

    Returns `(ok, reasons, measurements)`. Nothing is raised and nothing is
    substituted here: the caller decides what to do with a failure, so that
    the gate can be measured on a cohort without changing any result.

    `gv` is the fitted curve, `measured` the curve it was fitted to, `time`
    their shared sample times. `params` is the legacy
    `(t0, alpha, beta, A)` when there is one, used only for the finiteness
    check; `saturated` is the bound report from `fit_gamma_variate`, or the
    caller's own, since the shipped fitter's bounds are not comparable.
    """
    gv = np.asarray(gv, float)
    y = np.asarray(measured, float)
    t = np.asarray(time, float)
    reasons, m = [], {}

    dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0
    peak_meas = float(np.max(y)) if y.size else float("nan")
    peak_fit = float(np.max(gv)) if gv.size else float("nan")
    m["peak_measured"] = peak_meas
    m["peak_fitted"] = peak_fit

    # 1. numerical validity
    if not (np.isfinite(gv).all() and np.isfinite(y).all()):
        reasons.append("non-finite curve")
    if params is not None and not np.isfinite(np.asarray(params, float)).all():
        reasons.append("non-finite fit parameters")
    if not np.isfinite(peak_fit) or peak_fit <= 0:
        reasons.append("fitted curve has no positive peak")
    if not np.isfinite(peak_meas) or peak_meas <= 0:
        reasons.append("measured curve has no positive peak")
    if reasons:
        # Nothing below is meaningful once the curve is not a curve.
        return False, reasons, m

    # 1b. is there enough arterial signal to be worth fitting?
    #
    # This is the same `MIN_MEASURED_PEAK_HU` the measured-aggregate
    # fallback applies, asked here as well. It was previously asked only at
    # level 3, so an examination whose arterial curve peaks at 22 HU could
    # be fitted well, pass every fidelity check, and ship -- fidelity to a
    # curve that is not arterial. The numerical audit found one such
    # examination in 79. A fit cannot be better than the curve it is fitted
    # to, so the question belongs at every level.
    if peak_meas < min_measured_peak_hu:
        reasons.append(f"measured arterial peak {peak_meas:.1f} HU below "
                       f"{min_measured_peak_hu:g} HU")

    # 2. parameter-bound saturation
    #
    # Not every bound is evidence of a failed fit. `t0` at zero means the
    # bolus was already arriving in the first frame, which several studies in
    # this cohort genuinely do; time cannot be negative, so the optimiser is
    # sitting on physics rather than running out of room. The shape bound at
    # alpha = 15 is the opposite case -- an arbitrary clamp with nothing
    # behind it -- and a fit resting there has not converged to a
    # gamma-variate. Benign saturations are recorded and not counted.
    sat = list(saturated or [])
    m["saturated"] = sat
    m["saturated_benign"] = [x for x in sat if x in BENIGN_SATURATION]
    for x in sat:
        if x not in BENIGN_SATURATION:
            reasons.append(f"parameter saturated: {x}")

    # 3. fitted-to-measured peak ratio  (existing candidate criterion)
    pr = peak_fit / peak_meas
    m["peak_ratio"] = float(pr)
    if not (peak_ratio_range[0] <= pr <= peak_ratio_range[1]):
        reasons.append(f"peak ratio {pr:.3g} outside "
                       f"[{peak_ratio_range[0]}, {peak_ratio_range[1]}]")

    # 4. fitted-to-measured first-pass integral ratio
    fpe = first_pass_end(y)
    im = float(trapezoid(y[:fpe], t[:fpe]))
    if_ = float(trapezoid(gv[:fpe], t[:fpe]))
    m["first_pass_end_frame"] = int(fpe)
    m["integral_measured"] = im
    m["integral_fitted"] = if_
    ir = (if_ / im) if im > 0 else float("nan")
    m["integral_ratio"] = float(ir)
    if not (np.isfinite(ir)
            and integral_ratio_range[0] <= ir <= integral_ratio_range[1]):
        reasons.append(f"first-pass integral ratio {ir:.3g} outside "
                       f"[{integral_ratio_range[0]}, {integral_ratio_range[1]}]")

    # 5. bolus onset and peak timing consistency
    k_meas, k_fit = int(np.argmax(y)), int(np.argmax(gv))
    ttp_err = abs(float(t[k_fit]) - float(t[k_meas])) / dt
    m["ttp_measured_s"] = float(t[k_meas])
    m["ttp_fitted_s"] = float(t[k_fit])
    m["ttp_err_frames"] = float(ttp_err)
    if ttp_err > ttp_tol_frames:
        reasons.append(f"fitted peak {ttp_err:.1f} frames from measured "
                       f"(limit {ttp_tol_frames:g})")

    # 6. normalised residual
    nrmse = float(np.sqrt(np.mean((gv - y) ** 2)) / peak_meas)
    m["nrmse"] = nrmse
    if nrmse > nrmse_max:
        reasons.append(f"normalised residual {nrmse:.3f} > {nrmse_max:g}")

    # 7. acquisition-aware timing: is the first pass actually sampled?
    rise = k_meas
    tail = (len(y) - 1) - k_meas
    m["rise_frames"] = int(rise)
    m["tail_frames"] = int(tail)
    if rise < min_rise_frames:
        reasons.append(f"peak at frame {k_meas}: no rising limb sampled")
    if tail < min_tail_frames:
        reasons.append(f"only {tail} frames after the peak: the descending "
                       f"limb is extrapolated, not measured")

    # Is the measured curve a bolus at all? This is a property of the data,
    # not of the fit, so it fails every level of the hierarchy alike and
    # therefore flags the examination -- which is the intended outcome: no
    # arterial curve can be recovered from a one-frame spike.
    width = peak_width_frames(y)
    m["peak_width_frames"] = width
    if width < min_peak_width_frames:
        reasons.append(f"measured curve is above half its peak for only "
                       f"{width} contiguous frame(s): a spike, not a bolus")

    return (not reasons), reasons, m


# ---------------------------------------------------------------------------
# The constrained deterministic refit, and the hierarchy it sits in
# ---------------------------------------------------------------------------

# The refit ladder. Each rung is a (window, weighting) pair; the first rung
# whose fit passes QC is taken, and which rung fired is recorded.
#
# A ladder rather than one configuration because the two failure modes in
# this cohort pull in opposite directions and no single setting answers both.
# An arterial curve that settles onto a plateau a fifth of its peak high --
# recirculation the gamma-variate cannot represent -- drags a full-curve fit
# to alpha = 1, the slowest decay available, and costs a fifth of the peak.
# A curve with a noisy pre-bolus stretch does the opposite under a first-pass
# window: the optimiser buys the early samples with a very early onset and a
# very sharp rise, and alpha goes to its upper bound. Fitting the first pass
# is the physiologically correct domain and is tried first; the full curve is
# the alternative when the first-pass window is the thing that is unreliable.
#
# The rung is chosen by QC rather than by residual, deliberately. Sums of
# squares over different windows are not comparable, and the question being
# asked is not "which fit is closest" but "which fit is admissible".
REFIT_LADDER = (
    ("first_pass", "uniform"),
    ("full", "uniform"),
    ("first_pass", "amplitude"),
    ("full", "amplitude"),
)


def _weight_vector(curve, scheme):
    """Sample weights for the refit. `uniform` is the default everywhere."""
    y = np.asarray(curve, float)
    if scheme == "uniform":
        return None
    if scheme == "amplitude":
        # Concentrates the fit where the arterial signal is, which is what
        # the shipped `0.01 + exp(-curve)` array does by accident and at a
        # ratio nobody chose. Square-rooted so the concentration is gradual,
        # and floored so a baseline sample still constrains the onset.
        pk = float(np.max(y))
        if not np.isfinite(pk) or pk <= 0:
            return None
        return np.sqrt(np.clip(y, 0.0, None) / pk) + 0.1
    raise ValueError(f"unknown weighting scheme {scheme!r}")


def refit_aif(curve, time, ladder=REFIT_LADDER, **qc_kw):
    """
    Constrained deterministic refit of one arterial curve.

    Walks `ladder`, fitting with `fit_gamma_variate` on the named window with
    the named weighting, and returns the first result that passes
    `qc_final_fit` against the full measured curve. When none passes, the
    result with the fewest QC failures (ties broken by normalised residual)
    is returned with `ok=False`, so the caller still has something to
    report and to fall through from.

    Returns a dict: `fit` (FitResult), `ok`, `reasons`, `measurements`,
    `rung` (index), `window`, `weighting`, `attempts`.
    """
    y = np.asarray(curve, float)
    t = np.asarray(time, float)
    attempts, best = [], None

    for k, (window, weighting) in enumerate(ladder):
        if window == "full":
            sl = slice(0, len(y))
        elif window == "first_pass":
            sl = slice(0, first_pass_end(y))
        else:
            raise ValueError(f"unknown window {window!r}")
        if sl.stop - sl.start < 4:
            attempts.append(dict(rung=k, window=window, weighting=weighting,
                                 ok=False, reasons=["window too short"]))
            continue

        r = fit_gamma_variate(y[sl], t[sl],
                              weights=_weight_vector(y[sl], weighting))
        if r is None:
            attempts.append(dict(rung=k, window=window, weighting=weighting,
                                 ok=False, reasons=["fit did not converge"]))
            continue

        # Scored against the FULL measured curve, never the window it was
        # fitted on: a fit that looks excellent on eight samples and misses
        # the bolus is not admissible because the window was generous.
        gv = r.curve(t)
        ok, reasons, meas = qc_final_fit(gv, y, t, params=r.legacy,
                                         saturated=r.saturated, **qc_kw)
        rec = dict(rung=k, window=window, weighting=weighting, ok=bool(ok),
                   reasons=list(reasons), nrmse=float(meas.get("nrmse", np.inf)),
                   alpha=float(r.alpha), peak=float(r.A))
        attempts.append(rec)
        out = dict(fit=r, ok=bool(ok), reasons=list(reasons),
                   measurements=meas, rung=k, window=window,
                   weighting=weighting)
        if ok:
            out["attempts"] = attempts
            return out
        key = (len(reasons), float(meas.get("nrmse", np.inf)))
        if best is None or key < best[0]:
            best = (key, out)

    if best is None:
        return dict(fit=None, ok=False, reasons=["no refit converged"],
                    measurements={}, rung=-1, window=None, weighting=None,
                    attempts=attempts)
    out = best[1]
    out["attempts"] = attempts
    return out


def prepare_measured_aif(curve, time, smooth=True,
                         min_peak_hu=MIN_MEASURED_PEAK_HU):
    """
    The measured aggregate, made usable as an AIF in its own right.

    Three operations, each of which the gamma-variate fit performs implicitly
    and which therefore have to be performed explicitly once the fit is not
    being used:

    * **baseline correction.** The concentration series is already
      baseline-subtracted per voxel, but the aggregate of a trimmed mean over
      aligned candidates carries a small residual offset. The median of the
      pre-onset samples is removed, where onset is the last frame before the
      peak at or below a tenth of it. With fewer than two pre-onset samples
      nothing is subtracted rather than something arbitrary.
    * **smoothing.** A three-point moving average, endpoints preserved. The
      fitted curve is smooth by construction; deconvolving against an
      unsmoothed measured curve puts the sampling noise of one time series
      into every voxel's residue function.
    * **negative clipping.** A concentration cannot be negative, and the
      deconvolution matrix is built from these samples.

    Returns `(curve, ok, reasons, measurements)`. `ok` is False when the
    measured curve is itself unsuitable -- which is the fourth rung of the
    hierarchy, where the examination is flagged rather than silently given a
    curve nobody should use.
    """
    y = np.asarray(curve, float).copy()
    t = np.asarray(time, float)
    m, reasons = {}, []

    if y.size < 4 or not np.isfinite(y).all():
        return y, False, ["measured aggregate is not a finite curve"], m

    k = int(np.argmax(y))
    pk_raw = float(y[k])
    m["peak_raw"] = pk_raw

    idx = np.where(y[:k] <= 0.10 * pk_raw)[0] if k > 0 else np.array([], int)
    n_pre = int(idx[-1]) + 1 if idx.size else 0
    if n_pre >= 2:
        base = float(np.median(y[:n_pre]))
        y = y - base
        m["baseline_removed"] = base
    else:
        m["baseline_removed"] = 0.0
    m["n_prebolus_frames"] = n_pre

    if smooth:
        sm = np.convolve(y, np.ones(3) / 3.0, mode="same")
        sm[0], sm[-1] = y[0], y[-1]
        y = sm
    y = np.clip(y, 0.0, None)

    pk = float(np.max(y))
    k = int(np.argmax(y))
    m["peak"] = pk
    m["ttp_s"] = float(t[k])
    m["first_pass_end_frame"] = int(first_pass_end(y))
    m["integral_first_pass"] = float(
        trapezoid(y[:m["first_pass_end_frame"]], t[:m["first_pass_end_frame"]]))
    m["integral_full"] = float(trapezoid(y, t))

    if not np.isfinite(pk) or pk <= 0:
        reasons.append("measured aggregate has no positive peak")
    elif pk < min_peak_hu:
        reasons.append(f"measured arterial peak {pk:.1f} HU below "
                       f"{min_peak_hu:g} HU")
    if k < MIN_RISE_FRAMES:
        reasons.append("measured peak is in the first frame: no rising limb")
    if (len(y) - 1) - k < MIN_TAIL_FRAMES:
        reasons.append("fewer than two frames after the measured peak")
    # Measured on the RAW curve, before the three-point average: smoothing
    # a one-frame spike produces a three-frame bump, and the question here
    # is whether the data ever contained a bolus, not whether the filter can
    # manufacture the shape of one.
    width = peak_width_frames(np.asarray(curve, float))
    m["peak_width_frames"] = width
    if width < MIN_PEAK_WIDTH_FRAMES:
        reasons.append(f"measured curve is above half its peak for only "
                       f"{width} contiguous frame(s): a spike, not a bolus")

    return y, (not reasons), reasons, m


def select_final_aif(agg_measured, time, shipped_curve=None,
                     shipped_params=None, shipped_saturated=None,
                     enable_refit=True, enable_measured=True, **qc_kw):
    """
    The hierarchy, in one place.

    1. the standard aggregate fit, if it passes QC;
    2. otherwise a constrained deterministic refit, if that passes;
    3. otherwise the measured aggregate, baseline-corrected and smoothed,
       if the measured curve is itself usable;
    4. otherwise the examination is flagged, and the best curve available is
       returned anyway so the pipeline produces a result rather than
       stranding a batch -- with `flagged=True` and the reason recorded.

    Returns a dict carrying the chosen `curve`, the `method` that produced
    it, the QC verdict at every level that ran, and the arterial
    measurements. Nothing in here raises, and nothing in here is random.
    """
    t = np.asarray(time, float)
    y = np.asarray(agg_measured, float)
    rec = {"levels": []}

    # --- level 1: the standard aggregate fit --------------------------------
    if shipped_curve is not None:
        ok1, why1, m1 = qc_final_fit(shipped_curve, y, t,
                                     params=shipped_params,
                                     saturated=shipped_saturated, **qc_kw)
        rec["levels"].append({"level": 1, "method": "aggregate_fit",
                              "ok": bool(ok1), "reasons": list(why1)})
        rec["qc_aggregate_fit"] = {"ok": bool(ok1), "reasons": list(why1),
                                   "measurements": m1}
        if ok1:
            rec.update(curve=np.asarray(shipped_curve, float),
                       method="aggregate_fit", fallback_level=1,
                       flagged=False, qc_ok=True, qc_reasons=[],
                       measurements=m1, params=shipped_params)
            return rec
    else:
        rec["qc_aggregate_fit"] = None

    # --- level 2: constrained deterministic refit ---------------------------
    if enable_refit:
        r2 = refit_aif(y, t, **qc_kw)
        rec["levels"].append({"level": 2, "method": "refit",
                              "ok": bool(r2["ok"]),
                              "reasons": list(r2["reasons"]),
                              "rung": r2["rung"], "window": r2["window"],
                              "weighting": r2["weighting"]})
        rec["refit"] = {k: v for k, v in r2.items() if k != "fit"}
        if r2["fit"] is not None:
            rec["refit"]["fit"] = r2["fit"].as_dict()
        if r2["ok"]:
            rec.update(curve=r2["fit"].curve(t), method="refit",
                       fallback_level=2, flagged=False, qc_ok=True,
                       qc_reasons=[], measurements=r2["measurements"],
                       params=r2["fit"].legacy)
            return rec

    # --- level 3: the measured aggregate ------------------------------------
    if enable_measured:
        curve3, ok3, why3, m3 = prepare_measured_aif(y, t)
        rec["levels"].append({"level": 3, "method": "measured",
                              "ok": bool(ok3), "reasons": list(why3)})
        rec["measured"] = {"ok": bool(ok3), "reasons": list(why3),
                           "measurements": m3}
        if ok3:
            rec.update(curve=curve3, method="measured", fallback_level=3,
                       flagged=False, qc_ok=True, qc_reasons=[],
                       measurements=m3, params=None)
            return rec

    # --- level 4: flagged ---------------------------------------------------
    why = []
    for lv in rec["levels"]:
        why.extend(f"L{lv['level']} {lv['method']}: {r}" for r in lv["reasons"])
    fallback_curve = None
    if enable_measured:
        fallback_curve = prepare_measured_aif(y, t)[0]
    elif shipped_curve is not None:
        fallback_curve = np.asarray(shipped_curve, float)
    if fallback_curve is None:
        fallback_curve = y.copy()
    rec.update(curve=fallback_curve, method="flagged", fallback_level=4,
               flagged=True, qc_ok=False, qc_reasons=why,
               measurements=rec.get("measured", {}).get("measurements", {}),
               params=None)
    return rec
