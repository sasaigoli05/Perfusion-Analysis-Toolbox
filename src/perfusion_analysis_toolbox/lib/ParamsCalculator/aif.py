import json
import numpy as np
from numpy import trapezoid
from scipy.ndimage import binary_dilation, binary_erosion, label
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

from . import aif_fit

# ==============================================================================
#                             MAIN AIF FUNCTION
# ==============================================================================

# Frame interval fallback, in seconds.
#
# This used to be the pipeline's only source of timing: every study was
# assumed to sample at 1.5s. Any cohort that happens to sample at 1.5s looks
# perfectly healthy, and any other protocol silently gets wrong AIF lead-time
# gates, wrong Tmax and wrong CBF while still producing plausible maps. TR is
# now measured from the DICOM acquisition times and passed in by the caller;
# this remains only so a direct call to this module without timing is
# obviously wrong rather than subtly wrong.
FALLBACK_TR = 1.5
N_TOP_AIF = 30
MAX_REFINEMENT_ITERS = 40

# Physiological clamp ranges for the gamma-variate shape parameters. The fit
# sanity gate rejects any solution sitting on one of these bounds: a parameter
# pinned to its limit means the optimiser ran out of room rather than
# converging, and the resulting curve is not a real bolus.
ALPHA_RANGE = (1.0, 15.0)
BETA_RANGE = (0.3, 10.0)

# A fitted AIF peak this far from the measured peak means the amplitude has
# collapsed (or blown up). Deconvolving against such a curve produces a
# meaningless CBF scale, so those candidates are excluded from selection.
PEAK_RATIO_RANGE = (0.5, 2.0)

# Tolerance for deciding a fitted parameter is sitting on its bound.
BOUND_TOL = 1e-3

# Peak enhancement above this is not blood. Arterial enhancement in CTP peaks
# in the low hundreds of Hounsfield units; far above that means bone,
# calcification, or a bone edge swept through the voxel by head motion. The
# existing amplitude window is relative to the candidate pool's own median,
# so when the pool is the vessel mask it scales up with the artifact it is
# supposed to exclude. This bound does not.
MAX_ARTERIAL_PEAK_HU = 800.0

# Contrast reaches a feeding artery before the tissue it supplies, so a valid
# AIF peaks ahead of the parenchymal peak -- typically by a few seconds.
# A candidate peaking at or after the tissue is venous, parenchymal, or
# mistimed, and deconvolving against it forces every residue function to peak
# at t=0, which collapses Tmax to zero across the brain. A candidate peaking
# implausibly early is an artifact that happened to spike before the bolus.
AIF_LEAD_RANGE_S = (1.0, 8.0)

# Rather than drop the lead-time gate when few voxels pass it, accept a
# smaller candidate pool. The gate is only abandoned below this count.
MIN_AIF_CANDIDATES = 5

# ------------------------------------------------------------------------
# Region-based candidate selection
# ------------------------------------------------------------------------
# Scoring individual voxels gives an artifact no way to disqualify itself: a
# bone edge swept through one voxel by head motion produces a large, early,
# narrow curve and wins on every voxel-wise criterion there is. Requiring
# candidates to be connected components of plausible size instead means such
# a voxel has to be part of a coherent vascular structure to be considered at
# all, and the curve that gets fitted is a regional mean rather than one
# noisy time series.

# In-plane morphology applied to the seed mask before labelling: dilate to
# bridge gaps along a vessel, then erode to shed the single-voxel specks
# that survive thresholding.
REGION_DILATE_RADIUS = 3
REGION_ERODE_RADIUS = 3

# Plausible size for an arterial region, in voxels. Deliberately loose: at
# 0.39 mm in-plane an ICA cross-section alone is ~80 voxels per slice. A
# tight ceiling rejects the real arterial component and leaves only the
# fragments around it, which is worse than no ceiling at all. The curve-level
# gates below are what actually decide whether a region is arterial.
REGION_VOLUME_RANGE = (10, 3000)

# The mean curve of an arterial region must out-peak the parenchyma by this
# factor. Voxel-level gating cannot enforce this, because the gates are
# applied per voxel while the curve that gets fitted is a regional mean --
# an average of gated voxels can still be grey matter.
REGION_MIN_PEAK_RATIO = 3.0

# How many surviving regions are handed to the gamma-variate fitter.
N_TOP_REGIONS = 10

# Sum of squared second differences of the min-max normalised mean curve,
# per sample. An arterial first pass is a smooth single rise and fall; a
# curve that fails this is bimodal, spiky, or noise. Relaxed progressively
# when nothing passes at the strict value.
SMOOTHNESS_THRESHOLD = 0.04
SMOOTHNESS_RELAXATION = (1.0, 2.0, 5.0, 10.0)

# Area-under-curve percentile used to seed regions, strictest first. The TTP
# threshold is the complementary percentile, so relaxing one relaxes both.
AUC_PERCENTILE_LADDER = (95, 85, 75, 65, 55, 45, 35, 25, 15, 5)

# In-plane erosion of the brain mask before seeding, as a fraction of the
# in-plane matrix size. Skull left inside the mask by imperfect masking or
# residual motion sits at the rim; eroding it away is a spatial defence
# against the same artifact MAX_ARTERIAL_PEAK_HU catches by intensity.
BRAIN_ERODE_FRACTION = 15

# ------------------------------------------------------------------------
# Cluster-based candidate selection
# ------------------------------------------------------------------------
# Both other modes end in a ranking, and a ranking over incommensurable
# quantities needs weights. The voxel scorer spends two of them:
#
#     score = norm(peak) - 0.4 * norm(ttp) - 0.4 * norm(width)
#
# Those 0.4s trade off three quantities that have been min-max normalised
# against the candidate pool, so what `0.4` means depends on the spread of
# that particular study's pool -- the same number is a different trade in
# every patient, and no value of it could be defended from the literature
# because the quantity it scales has no units.
#
# Clustering removes the need for them rather than retuning them. Curves are
# normalised to unit area, which discards amplitude and leaves shape; k-means
# then groups by shape alone, and the group that is most arterial is kept.
# Repeating on the survivors concentrates the set onto the earliest, most
# compact bolus without ever trading one property against another.
#
# The arterial criterion is the first moment of the unit-area curve,
# M1 = sum(t * c(t)) / sum(c(t)): the centroid of the bolus in time. Early and
# narrow both lower it, so "earliest arrival" and "highest peak" -- which are
# separate criteria in the literature -- collapse into one number once the
# area is normalised away, and no weight is needed to combine them.
CLUSTER_K = 5

# Rounds are capped only so a pathological study cannot spin; termination is
# normally by the set becoming too small to split or stopping shrinking.
CLUSTER_MAX_ROUNDS = 20

# Below this the set cannot be meaningfully partitioned into CLUSTER_K groups.
CLUSTER_MIN_SPLIT = 2 * CLUSTER_K

# k-means on every gated voxel is wasteful at 512x512x22; a random subsample
# estimates the same cluster structure. Sampling is seeded so a run is
# reproducible.
CLUSTER_MAX_VOXELS = 20000
CLUSTER_SEED = 0

# ------------------------------------------------------------------------
# Hybrid selection: pre-select, cluster, aggregate, judge downstream
# ------------------------------------------------------------------------
# Plain clustering over the whole gated brain does not work, and the reason
# is instructive. The overwhelming mass of curves is parenchyma, so k-means
# puts almost everything in one blob and leaves a handful of outliers in tiny
# clusters; those outliers have the earliest first moment and win. Selecting
# the extreme of a large noisy pool picks noise -- the same failure as
# ranking 30 candidates by argmin(t0), reached by a different route.
#
# Three changes fix it, and none of them reintroduces a trade-off weight:
#
#   pre-select  Cluster a pool that is already plausibly arterial, using the
#               same distribution-relative AUC/TTP ladder region mode uses,
#               instead of the whole brain.
#   aggregate   Take a trimmed mean of the retained cluster after aligning
#               its members, rather than one voxel or a plain mean. Timing
#               jitter between members otherwise smears the average into
#               something wider than any curve that went into it.
#   judge       Carry several candidates forward and choose between them by
#               what they do to the residue functions, not by what the curves
#               look like. One scalar, one argmin.
#
# The downstream criterion is the mean Wu oscillation index over a random
# sample of brain voxels: a well-conditioned AIF yields residues that decay,
# a mistimed or mis-shaped one yields residues that ring.
#
# Known degeneracy, stated so it gets checked rather than discovered: a very
# wide AIF over-regularises and also produces smooth residues, so minimising
# OI alone would prefer the widest curve. The physiological gates are what
# prevent that -- candidates must still out-peak parenchyma and lead it by
# 1-8 s -- so this is gate first, rank second, and the gates are doing
# load-bearing work. If the gates are ever loosened, re-check this.
HYBRID_N_CANDIDATES = 6

# Fraction trimmed from each tail per time point when averaging a cluster.
HYBRID_TRIM_FRAC = 0.2

# Voxels sampled for downstream judging. Deconvolution here is a (T x T)
# solve against a few thousand curves, which is cheap next to a full map.
HYBRID_JUDGE_VOXELS = 2000

# Maximum realignment applied to a cluster member before averaging, in
# frames. Members of one arterial cluster differ by sub-bolus jitter, not by
# a different bolus; a larger shift would be averaging unrelated curves.
HYBRID_MAX_ALIGN_SHIFT = 3

# Truncation used for the judging deconvolution only. It is deliberately the
# pipeline default rather than a tuned value: judging candidates under a
# regularisation they will not be used with would measure the wrong thing.
HYBRID_JUDGE_SVD_FRAC = 0.20


def _jsonable(obj):
    """Numpy scalars and arrays to built-in types, recursively.

    `aif_params.json` is the only durable record of what the arterial stage
    did, and `json.dump` refuses a numpy float. Returning None for None keeps
    the absent-section case readable in the file.
    """
    import numbers
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, numbers.Real):
        v = float(obj)
        return v if np.isfinite(v) else None
    return obj


def _curve_smoothness(curve):
    """
    Roughness of a curve: mean squared second difference after min-max
    normalisation, so the result does not depend on amplitude.

    Lower is smoother. A clean arterial first pass sits well below
    SMOOTHNESS_THRESHOLD; a bimodal or noise-dominated curve does not.
    Returns infinity for curves too short or too flat to judge.
    """
    curve = np.asarray(curve, dtype=float).reshape(-1)
    if curve.size < 3:
        return float("inf")
    span = float(curve.max() - curve.min())
    if span <= 1e-9:
        return float("inf")
    normalised = (curve - curve.min()) / span
    return float(np.sum(np.diff(normalised, n=2) ** 2) / curve.size)


def _eroded_brain(mask):
    """
    Brain mask eroded in-plane, to keep skull out of AIF candidacy.

    Erosion is in-plane only: slices are thick relative to the in-plane
    resolution, and eroding through them would remove whole slices at the
    vertex and skull base -- which is where the arteries are.
    """
    n_iter = max(1, int(mask.shape[2] // BRAIN_ERODE_FRACTION) // 2)
    return binary_erosion(
        mask, structure=np.ones((1, 3, 3), dtype=bool), iterations=n_iter
    )


def _region_candidates(
    conc,
    mask,
    vessel_mask=None,
    tissue_ttp=None,
    tissue_peak=None,
    TR=FALLBACK_TR,
):
    """
    Find connected arterial regions and return their mean concentration curves.

    Seeds on voxels with high area-under-curve and early time-to-peak, cleans
    the seed mask morphologically, labels connected components, and keeps the
    components that are of plausible size and whose mean curve is smooth
    enough to be a first pass. Thresholds are relaxed along a ladder until
    something survives; the physiological gates (amplitude, lead time) are
    never relaxed.

    Returns
    -------
    coords : list of (z, r, c) region centroids
    curves : (n_regions, nT) mean curve per region
    gates : dict of diagnostics, or None if no region survived
    """
    nZ, nY, nX, nT = conc.shape
    brain = _eroded_brain(np.asarray(mask, dtype=bool))
    if not brain.any():
        brain = np.asarray(mask, dtype=bool)

    peaks = conc.max(axis=-1)
    ttp = conc.argmax(axis=-1)
    auc = conc.sum(axis=-1)

    amp_ok = peaks <= MAX_ARTERIAL_PEAK_HU
    if tissue_ttp is not None:
        lead_s = (float(tissue_ttp) - ttp) * float(TR)
        lead_ok = (lead_s >= AIF_LEAD_RANGE_S[0]) & (
            lead_s <= AIF_LEAD_RANGE_S[1]
        )
    else:
        lead_ok = np.ones(peaks.shape, dtype=bool)

    searchable = brain & amp_ok & lead_ok
    gates = {
        "mode": "region",
        "n_candidates": int(brain.sum()),
        "rejected_amplitude": int((brain & ~amp_ok).sum()),
        "rejected_lead_time": int((brain & ~lead_ok).sum()),
        "tissue_ttp": None if tissue_ttp is None else int(tissue_ttp),
        "lead_gate_dropped": False,
    }
    print(
        f"[AIF] Region search: {int(searchable.sum())}/{int(brain.sum())} "
        f"eroded-brain voxels pass the physiological gates "
        f"(rejected {gates['rejected_amplitude']} on peak > "
        f"{MAX_ARTERIAL_PEAK_HU:.0f} HU, {gates['rejected_lead_time']} on "
        f"lead time)"
    )
    if not searchable.any():
        return [], np.zeros((0, nT)), None

    auc_pool = auc[searchable]
    ttp_pool = ttp[searchable]
    dil = np.ones((1, REGION_DILATE_RADIUS, REGION_DILATE_RADIUS), dtype=bool)
    ero = np.ones((1, REGION_ERODE_RADIUS, REGION_ERODE_RADIUS), dtype=bool)
    vol_lo, vol_hi = REGION_VOLUME_RANGE

    for pct in AUC_PERCENTILE_LADDER:
        auc_thr = float(np.percentile(auc_pool, pct))
        ttp_thr = float(np.percentile(ttp_pool, 100 - pct))
        seed = searchable & (auc > auc_thr) & (ttp <= ttp_thr) & (ttp > 0)
        if not seed.any():
            continue

        seed = binary_erosion(binary_dilation(seed, dil), ero)
        labels, n_regions = label(seed)
        if n_regions == 0:
            continue

        for relax in SMOOTHNESS_RELAXATION:
            limit = SMOOTHNESS_THRESHOLD * relax
            found = []
            for idx in range(1, n_regions + 1):
                region = labels == idx
                vol = int(region.sum())
                if vol < vol_lo or vol > vol_hi:
                    continue
                curve = conc[region].mean(axis=0).astype(float)

                # Gate the curve that will actually be fitted, not only the
                # voxels it came from. A mean over voxels that each pass the
                # lead-time test can still peak somewhere else entirely, and
                # an average of gated voxels can still be parenchyma.
                if tissue_peak is not None and curve.max() < (
                    REGION_MIN_PEAK_RATIO * tissue_peak
                ):
                    continue
                if tissue_ttp is not None:
                    region_lead = (
                        float(tissue_ttp) - int(np.argmax(curve))
                    ) * float(TR)
                    if not (
                        AIF_LEAD_RANGE_S[0]
                        <= region_lead
                        <= AIF_LEAD_RANGE_S[1]
                    ):
                        continue

                smoothness = _curve_smoothness(curve)
                if smoothness > limit:
                    continue

                # Favours curves that come back down after the peak. A
                # venous or parenchymal curve plateaus instead, and a
                # first-pass arterial curve is what deconvolution needs.
                washout = float(curve.max() - curve[-3:].mean())
                if washout <= 0:
                    continue

                zz, rr, cc = np.nonzero(region)
                found.append(
                    {
                        "coord": (
                            int(round(zz.mean())),
                            int(round(rr.mean())),
                            int(round(cc.mean())),
                        ),
                        "curve": curve,
                        "vol": vol,
                        "smoothness": smoothness,
                        "score": vol * washout / (smoothness + 1e-9),
                    }
                )

            if found:
                found.sort(key=lambda r: r["score"], reverse=True)
                found = found[:N_TOP_REGIONS]
                gates.update(
                    auc_percentile=pct,
                    smoothness_limit=float(limit),
                    smoothness_relaxed=bool(relax > 1.0),
                    n_regions_labelled=int(n_regions),
                    n_selected=len(found),
                    region_volumes=[r["vol"] for r in found],
                    region_smoothness=[
                        round(r["smoothness"], 5) for r in found
                    ],
                )
                print(
                    f"[AIF] {len(found)} region(s) accepted at AUC "
                    f"percentile {pct}, smoothness <= {limit:.3f} "
                    f"(of {n_regions} labelled); volumes "
                    f"{[r['vol'] for r in found]}"
                )
                return (
                    [r["coord"] for r in found],
                    np.stack([r["curve"] for r in found]),
                    gates,
                )

    print(
        "[AIF] No connected region satisfied the volume and smoothness "
        "constraints at any threshold — falling back to voxel scoring."
    )
    return [], np.zeros((0, nT)), None


def _cluster_candidates(
    conc,
    mask,
    vessel_mask=None,
    tissue_ttp=None,
    tissue_peak=None,
    TR=FALLBACK_TR,
):
    """
    Select the arterial input by iterative k-means on curve shape.

    The physiological gates are applied exactly as in region mode -- eroded
    brain, a peak amplitude blood can reach, a lead time ahead of the
    parenchymal peak -- and everything after that is unsupervised. Surviving
    curves are normalised to unit area so only shape remains, k-means splits
    them into CLUSTER_K groups, and the group whose mean has the earliest
    first moment is kept. The split repeats on the survivors until the set is
    too small to partition or stops shrinking.

    The AIF is the *mean curve of the final cluster*, not a single voxel, so
    the result is an average over the voxels that agree on bolus shape rather
    than one noisy time series. One candidate is returned, which makes the
    downstream `argmin(t0)` winner rule a no-op: selection has already
    happened, without weights.

    Attribution: this is the family of methods introduced for DSC-MRI by
    Mouridsen et al. (2006), not a reimplementation of that paper. The
    normalise/cluster/retain-and-repeat structure is theirs; the specific
    retention criterion here (first moment of the unit-area curve) is stated
    above and chosen because it needs no weight. Published variants rank
    clusters on peak height and arrival separately. Do not cite this as
    Mouridsen 2006 without checking the original against it.

    Returns
    -------
    coords : [(z, r, c)] centroid of the final cluster, or []
    curves : (1, nT) its mean curve, or (0, nT)
    gates : dict of diagnostics, or None if nothing survived
    """
    from scipy.cluster.vq import kmeans2

    nZ, nY, nX, nT = conc.shape
    brain = _eroded_brain(np.asarray(mask, dtype=bool))
    if not brain.any():
        brain = np.asarray(mask, dtype=bool)

    peaks = conc.max(axis=-1)
    ttp = conc.argmax(axis=-1)
    auc = conc.sum(axis=-1)

    amp_ok = peaks <= MAX_ARTERIAL_PEAK_HU
    if tissue_ttp is not None:
        lead_s = (float(tissue_ttp) - ttp) * float(TR)
        lead_ok = (lead_s >= AIF_LEAD_RANGE_S[0]) & (
            lead_s <= AIF_LEAD_RANGE_S[1]
        )
    else:
        lead_ok = np.ones(peaks.shape, dtype=bool)

    # Unit-area normalisation divides by the AUC, so a non-positive area is
    # not merely uninformative here, it is undefined.
    searchable = brain & amp_ok & lead_ok & (auc > 0) & (peaks > 0)

    gates = {
        "mode": "cluster",
        "n_candidates": int(brain.sum()),
        "rejected_amplitude": int((brain & ~amp_ok).sum()),
        "rejected_lead_time": int((brain & ~lead_ok).sum()),
        "tissue_ttp": None if tissue_ttp is None else int(tissue_ttp),
        "lead_gate_dropped": False,
        "k": int(CLUSTER_K),
    }
    n_search = int(searchable.sum())
    print(
        f"[AIF] Cluster search: {n_search}/{int(brain.sum())} eroded-brain "
        f"voxels pass the physiological gates (rejected "
        f"{gates['rejected_amplitude']} on peak > {MAX_ARTERIAL_PEAK_HU:.0f} "
        f"HU, {gates['rejected_lead_time']} on lead time)"
    )
    if n_search < CLUSTER_MIN_SPLIT:
        print(
            "[AIF] Too few gated voxels to cluster -- falling back to voxel "
            "scoring."
        )
        return [], np.zeros((0, nT)), None

    zz, rr, cc = np.nonzero(searchable)
    curves = conc[zz, rr, cc, :].astype(float)

    rng = np.random.default_rng(CLUSTER_SEED)
    if len(curves) > CLUSTER_MAX_VOXELS:
        sub = rng.choice(len(curves), CLUSTER_MAX_VOXELS, replace=False)
        zz, rr, cc, curves = zz[sub], rr[sub], cc[sub], curves[sub]
        gates["subsampled_to"] = int(CLUSTER_MAX_VOXELS)

    # Shape only: unit area discards amplitude, which is the quantity the
    # weighted score had to trade against the timing terms.
    shape = curves / curves.sum(axis=1, keepdims=True)
    tvec = np.arange(nT, dtype=float) * float(TR)

    members = np.arange(len(curves))
    sizes = [int(len(members))]
    for _ in range(CLUSTER_MAX_ROUNDS):
        if len(members) < CLUSTER_MIN_SPLIT:
            break
        data = shape[members]
        try:
            centroids, labels = kmeans2(
                data, CLUSTER_K, minit="++", seed=CLUSTER_SEED, missing="warn"
            )
        except Exception as exc:  # degenerate data; keep what we have
            print(f"[AIF] k-means stopped early ({exc}); keeping current set.")
            break

        counts = np.bincount(labels, minlength=CLUSTER_K)
        denom = np.maximum(centroids.sum(axis=1), 1e-12)
        m1 = (centroids * tvec[None, :]).sum(axis=1) / denom
        m1[counts == 0] = np.inf
        if not np.isfinite(m1).any():
            break

        best = int(np.argmin(m1))
        new_members = members[labels == best]
        # No progress means the partition is not separating anything further.
        if len(new_members) == 0 or len(new_members) == len(members):
            break
        members = new_members
        sizes.append(int(len(members)))

    gates["cluster_sizes"] = sizes
    gates["n_final"] = int(len(members))
    if len(members) == 0:
        return [], np.zeros((0, nT)), None

    mean_curve = curves[members].mean(axis=0)
    gates["final_m1_s"] = float(
        (mean_curve * tvec).sum() / max(mean_curve.sum(), 1e-12)
    )

    # The same curve-level check region mode applies: a mean over gated
    # voxels can still be parenchyma, and only the mean is fitted.
    if tissue_peak is not None and mean_curve.max() < (
        REGION_MIN_PEAK_RATIO * tissue_peak
    ):
        print(
            f"[AIF] Final cluster mean peaks at {mean_curve.max():.1f} HU, "
            f"below {REGION_MIN_PEAK_RATIO:.0f}x the parenchymal "
            f"{tissue_peak:.1f} HU -- falling back to voxel scoring."
        )
        return [], np.zeros((0, nT)), None

    coord = (
        int(round(float(zz[members].mean()))),
        int(round(float(rr[members].mean()))),
        int(round(float(cc[members].mean()))),
    )
    print(
        f"[AIF] {len(sizes) - 1} cluster round(s): "
        f"{' -> '.join(str(s) for s in sizes)} voxels; final mean peaks at "
        f"{mean_curve.max():.1f} HU, first moment "
        f"{gates['final_m1_s']:.2f}s, centroid {coord}"
    )
    return [coord], mean_curve[None, :], gates


def _align_and_average(curves, max_shift=HYBRID_MAX_ALIGN_SHIFT,
                       trim=HYBRID_TRIM_FRAC):
    """
    Robust aggregate of a set of curves: align to the medoid, trimmed mean.

    Averaging a cluster without aligning it smears the result, because
    members peak a frame or two apart and the mean of two offset boluses is
    wider than either. Aligning first keeps the aggregate as narrow as its
    members; trimming the tails stops one bad member -- a motion spike that
    survived the gates -- from dragging the average.

    Alignment is integer-frame and bounded: members of a single arterial
    cluster differ by jitter, so a large shift would mean the set was not
    one population in the first place.
    """
    curves = np.atleast_2d(np.asarray(curves, dtype=float))
    n, nT = curves.shape
    if n == 1:
        return curves[0].copy(), [0]

    # Unit-peak normalisation for the comparison only; the average is taken
    # on the original scale.
    peaks = np.maximum(curves.max(axis=1, keepdims=True), 1e-12)
    norm = curves / peaks

    # Medoid: the member closest to all the others. More robust than the
    # mean as a reference, and it is an actual observed curve.
    d = np.linalg.norm(norm[:, None, :] - norm[None, :, :], axis=2)
    ref = norm[int(np.argmin(d.sum(axis=1)))]

    shifts = []
    aligned = np.empty_like(curves)
    for i in range(n):
        best_s, best_score = 0, -np.inf
        for s in range(-max_shift, max_shift + 1):
            score = float(np.dot(np.roll(norm[i], s), ref))
            if score > best_score:
                best_s, best_score = s, score
        shifts.append(best_s)
        aligned[i] = np.roll(curves[i], best_s)
        # Rolling wraps; blank the wrapped region so a tail value cannot
        # reappear as an early sample.
        if best_s > 0:
            aligned[i, :best_s] = curves[i][0]
        elif best_s < 0:
            aligned[i, best_s:] = curves[i][-1]

    k = int(np.floor(trim * n))
    if n - 2 * k < 1:
        k = 0
    srt = np.sort(aligned, axis=0)
    out = srt[k: n - k].mean(axis=0) if k else aligned.mean(axis=0)
    return out, shifts


def _judge_candidates_downstream(conc, mask, curves, TR,
                                 svd_frac=HYBRID_JUDGE_SVD_FRAC,
                                 n_voxels=HYBRID_JUDGE_VOXELS, seed=0):
    """
    Score candidate AIFs by what they do to the residue functions.

    Every other criterion in this module judges the arterial curve by its own
    appearance. This one deconvolves a random sample of brain voxels against
    each candidate and measures the mean oscillation index of the resulting
    residues: a well-conditioned input function yields residues that decay,
    a mistimed or mis-shaped one yields residues that ring.

    Returns an array of mean OI, one per candidate; lower is better.
    """
    from . import svd as svd_mod

    curves = np.atleast_2d(np.asarray(curves, dtype=float))
    brain = np.asarray(mask, dtype=bool)
    zz, rr, cc = np.nonzero(brain)
    if len(zz) == 0:
        return np.full(len(curves), np.inf)

    rng = np.random.default_rng(seed)
    if len(zz) > n_voxels:
        sub = rng.choice(len(zz), n_voxels, replace=False)
        zz, rr, cc = zz[sub], rr[sub], cc[sub]
    C_T = conc[zz, rr, cc, :].T  # (T, N)

    scores = np.full(len(curves), np.inf)
    for i, aif_vec in enumerate(curves):
        try:
            G = svd_mod._build_circulant(aif_vec, 0)
            Ginv = svd_mod._pseudoinverse(G, svd_frac)
            R = ((1.0 / float(TR)) * (Ginv @ C_T)).T  # (N, T)
            # Signed residue: taking the absolute value first turns every
            # zero crossing into a cusp and inflates the very quantity
            # being measured.
            scores[i] = float(np.mean(svd_mod._oscillation_index(R)))
        except Exception as exc:
            print(f"[AIF] judging candidate {i} failed ({exc}); skipped.")
    return scores


def _hybrid_candidates(
    conc,
    mask,
    vessel_mask=None,
    tissue_ttp=None,
    tissue_peak=None,
    TR=FALLBACK_TR,
):
    """
    Pre-select, cluster, aggregate, then choose by downstream behaviour.

    Returns one candidate -- the aggregate whose residues oscillate least --
    so the downstream `argmin(t0)` winner rule is a no-op. See the constants
    block above for why each stage is there.
    """
    from scipy.cluster.vq import kmeans2

    nZ, nY, nX, nT = conc.shape
    brain = _eroded_brain(np.asarray(mask, dtype=bool))
    if not brain.any():
        brain = np.asarray(mask, dtype=bool)

    peaks = conc.max(axis=-1)
    ttp = conc.argmax(axis=-1)
    auc = conc.sum(axis=-1)

    amp_ok = peaks <= MAX_ARTERIAL_PEAK_HU
    if tissue_ttp is not None:
        lead_s = (float(tissue_ttp) - ttp) * float(TR)
        lead_ok = (lead_s >= AIF_LEAD_RANGE_S[0]) & (
            lead_s <= AIF_LEAD_RANGE_S[1]
        )
    else:
        lead_ok = np.ones(peaks.shape, dtype=bool)

    searchable = brain & amp_ok & lead_ok & (auc > 0) & (peaks > 0)
    gates = {
        "mode": "hybrid",
        "n_candidates": int(brain.sum()),
        "rejected_amplitude": int((brain & ~amp_ok).sum()),
        "rejected_lead_time": int((brain & ~lead_ok).sum()),
        "tissue_ttp": None if tissue_ttp is None else int(tissue_ttp),
        "lead_gate_dropped": False,
        "k": int(CLUSTER_K),
    }
    print(
        f"[AIF] Hybrid search: {int(searchable.sum())}/{int(brain.sum())} "
        f"eroded-brain voxels pass the physiological gates"
    )
    if not searchable.any():
        return [], np.zeros((0, nT)), None

    auc_pool = auc[searchable]
    ttp_pool = ttp[searchable]
    rng = np.random.default_rng(CLUSTER_SEED)

    cand_curves, cand_coords, cand_meta = [], [], []
    for pct in AUC_PERCENTILE_LADDER:
        if len(cand_curves) >= HYBRID_N_CANDIDATES:
            break
        auc_thr = float(np.percentile(auc_pool, pct))
        ttp_thr = float(np.percentile(ttp_pool, 100 - pct))
        # Pre-selection: a pool that is already plausibly arterial. This is
        # the step whose absence made plain clustering select outliers.
        pool = searchable & (auc > auc_thr) & (ttp <= ttp_thr) & (ttp > 0)
        n_pool = int(pool.sum())
        if n_pool < CLUSTER_MIN_SPLIT:
            continue

        zz, rr, cc = np.nonzero(pool)
        curves = conc[zz, rr, cc, :].astype(float)
        if len(curves) > CLUSTER_MAX_VOXELS:
            sub = rng.choice(len(curves), CLUSTER_MAX_VOXELS, replace=False)
            zz, rr, cc, curves = zz[sub], rr[sub], cc[sub], curves[sub]

        shape = curves / np.maximum(
            curves.sum(axis=1, keepdims=True), 1e-12
        )
        try:
            _centroids, labels = kmeans2(
                shape, CLUSTER_K, minit="++", seed=CLUSTER_SEED,
                missing="warn",
            )
        except Exception as exc:
            print(f"[AIF] k-means failed at p{pct} ({exc}); next rung.")
            continue

        for k in range(CLUSTER_K):
            sel = labels == k
            n_members = int(sel.sum())
            if n_members < 2:
                continue
            agg, _shifts = _align_and_average(curves[sel])
            # Gate the aggregate, not just the voxels it came from: an
            # average of gated voxels can still be parenchyma.
            if tissue_peak is not None and agg.max() < (
                REGION_MIN_PEAK_RATIO * tissue_peak
            ):
                continue
            if tissue_ttp is not None:
                lead = (float(tissue_ttp) - int(np.argmax(agg))) * float(TR)
                if not (
                    AIF_LEAD_RANGE_S[0] <= lead <= AIF_LEAD_RANGE_S[1]
                ):
                    continue
            if float(agg.max() - agg[-3:].mean()) <= 0:  # no washout
                continue
            cand_curves.append(agg)
            cand_coords.append(
                (
                    int(round(float(zz[sel].mean()))),
                    int(round(float(rr[sel].mean()))),
                    int(round(float(cc[sel].mean()))),
                )
            )
            cand_meta.append({"percentile": int(pct), "cluster": int(k),
                              "n_members": n_members})

    if not cand_curves:
        print(
            "[AIF] Hybrid: no cluster aggregate passed the gates at any "
            "rung -- falling back to voxel scoring."
        )
        return [], np.zeros((0, nT)), None

    cand_curves = np.vstack(cand_curves)
    print(
        f"[AIF] Hybrid: {len(cand_curves)} candidate aggregate(s) from rungs "
        f"{sorted({m['percentile'] for m in cand_meta})}; judging by residue "
        f"oscillation on {HYBRID_JUDGE_VOXELS} sampled voxels..."
    )
    oi = _judge_candidates_downstream(conc, mask, cand_curves, TR)
    best = int(np.argmin(oi))
    for i, (m, s) in enumerate(zip(cand_meta, oi)):
        mark = " <-- chosen" if i == best else ""
        print(
            f"[AIF]   p{m['percentile']:>2} cluster {m['cluster']} "
            f"n={m['n_members']:<6} peak={cand_curves[i].max():7.1f} HU  "
            f"OI={s:.5f}{mark}"
        )

    gates.update(
        {
            "n_aggregates": int(len(cand_curves)),
            "candidates": cand_meta,
            "oscillation_index": [float(x) for x in oi],
            "chosen_index": best,
            "chosen_percentile": cand_meta[best]["percentile"],
            "chosen_n_members": cand_meta[best]["n_members"],
            "chosen_oi": float(oi[best]),
        }
    )
    return [cand_coords[best]], cand_curves[best][None, :], gates


def _global_arterial_score(
    conc,
    mask,
    n_top=N_TOP_AIF,
    vessel_mask=None,
    tissue_ttp=None,
    TR=FALLBACK_TR,
):
    """
    Score all brain voxels globally and return top-N most arterial candidates.

    If vessel_mask is provided and contains at least n_top voxels within the
    brain mask, restricts the candidate pool to those voxels (high confidence
    arterial voxels from preprocessing). Falls back to the full brain if too few.

    tissue_ttp, when given, is the frame at which the parenchyma peaks.
    Candidates are then required to lead it by AIF_LEAD_RANGE_S.

    Returns
    -------
    coords : list of (z, r, c) tuples — one per selected voxel
    curves : np.ndarray of shape (n_top, nT) — corresponding CTC curves
    gates : dict describing which physiological gates rejected what
    """
    nZ, nY, nX, nT = conc.shape

    if vessel_mask is not None:
        vessel_in_mask = vessel_mask & mask
        n_vessel = int(vessel_in_mask.sum())
        print(f"[AIF] Vessel mask: {n_vessel} voxels inside brain mask")
        if n_vessel >= n_top:
            print(
                f"[AIF] Restricting AIF search to vessel mask ({n_vessel} voxels)"
            )
            zz, rr, cc = np.where(vessel_in_mask)
        else:
            print(
                f"[AIF] Too few vessel-mask voxels ({n_vessel}) — using full brain"
            )
            zz, rr, cc = np.where(mask)
    else:
        zz, rr, cc = np.where(mask)
    if len(zz) == 0:
        return [], np.zeros((0, nT)), {"n_candidates": 0}

    all_curves = conc[zz, rr, cc, :]  # (N, nT)
    peaks = all_curves.max(axis=1)
    ttp = np.argmax(all_curves, axis=1).astype(float)

    # Two-sided amplitude filter targeting pseudo-arterial voxels:
    #   lower: require > 2× median to skip pure parenchyma
    #   upper: cap at 6× median to exclude bone/artifact whose S0 was mis-estimated
    # Together this targets voxels with elevated first-pass enhancement that are
    # plausibly vascular without being bone or dural sinus artifacts.
    # If the range is too narrow (< n_top candidates), fall back to all voxels ≤ 6× median.
    pos_peaks = peaks[peaks > 0]
    peak_median = float(np.median(pos_peaks)) if len(pos_peaks) > 0 else 1.0
    peak_lo = 2.0 * peak_median
    peak_hi = 6.0 * peak_median
    print(
        f"[AIF] CTC peak median={peak_median:.1f}  arterial window=[{peak_lo:.1f}, {peak_hi:.1f}]"
    )

    ttp_min = max(2, int(0.05 * nT))
    ttp_max = int(0.75 * nT)

    # Absolute physiological gates. The relaxation ladder below never drops
    # these: they are what separates an artery from a bone edge or a vein,
    # and relaxing them is how an artifact wins selection.
    amp_ok = peaks <= MAX_ARTERIAL_PEAK_HU

    if tissue_ttp is not None:
        lead_s = (float(tissue_ttp) - ttp) * float(TR)
        lead_ok = (lead_s >= AIF_LEAD_RANGE_S[0]) & (
            lead_s <= AIF_LEAD_RANGE_S[1]
        )
    else:
        lead_ok = np.ones(peaks.shape, dtype=bool)

    hard = amp_ok & lead_ok
    gates = {
        "mode": "voxel",
        "n_candidates": int(len(zz)),
        "rejected_amplitude": int((~amp_ok).sum()),
        "rejected_lead_time": int((~lead_ok).sum()),
        "tissue_ttp": None if tissue_ttp is None else int(tissue_ttp),
        "lead_gate_dropped": False,
    }
    print(
        f"[AIF] Physiological gates: {int(hard.sum())}/{len(zz)} pass "
        f"(rejected {gates['rejected_amplitude']} on peak > "
        f"{MAX_ARTERIAL_PEAK_HU:.0f} HU, {gates['rejected_lead_time']} on "
        f"lead time outside {AIF_LEAD_RANGE_S[0]:.0f}-"
        f"{AIF_LEAD_RANGE_S[1]:.0f}s)"
    )

    if hard.sum() < MIN_AIF_CANDIDATES and tissue_ttp is not None:
        print(
            f"[AIF] WARNING: only {int(hard.sum())} voxel(s) lead the "
            f"parenchymal peak by {AIF_LEAD_RANGE_S[0]:.0f}-"
            f"{AIF_LEAD_RANGE_S[1]:.0f}s. Dropping the lead-time gate — the "
            "resulting AIF is mistimed and Tmax from it is not meaningful."
        )
        hard = amp_ok
        gates["lead_gate_dropped"] = True

    valid = hard & (ttp >= ttp_min) & (ttp <= ttp_max) & (peaks >= peak_lo)
    valid &= peaks <= peak_hi
    print(
        f"[AIF] Global search: {int(valid.sum())} / {len(zz)} brain voxels pass TTP+arterial window"
    )

    if valid.sum() < MIN_AIF_CANDIDATES:
        print(
            f"[AIF] Too few candidates — relaxing to all peaks ≤ {peak_hi:.1f}"
        )
        valid = (hard & (ttp >= ttp_min) & (ttp <= ttp_max) & (peaks > 0)) & (
            peaks <= peak_hi
        )

    if valid.sum() < MIN_AIF_CANDIDATES:
        print("[AIF] Warning: few voxels pass TTP window — relaxing it too")
        valid = hard & (peaks > 0)

    gates["n_passing"] = int(valid.sum())

    if not valid.any():
        # Nothing survived, even after both relaxations. Every reduction
        # below is over an empty array and raises `zero-size array to
        # reduction operation maximum`, which strands the examination with
        # a message that names numpy rather than the data. Returning an
        # empty pool instead lets the caller decide, and the caller has a
        # hierarchy whose fourth level is exactly "flag this examination".
        print("[AIF] WARNING: no brain voxel passes any arterial gate; "
              "returning an empty candidate pool.")
        gates["no_candidates"] = True
        return [], np.zeros((0, nT), float), gates

    v_zz = zz[valid]
    v_rr = rr[valid]
    v_cc = cc[valid]
    v_curves = all_curves[valid]
    v_peaks = peaks[valid]
    v_ttp = ttp[valid]

    widths = np.sum(v_curves > (v_peaks / 2.0)[:, None], axis=1).astype(float)
    widths = np.maximum(widths, 1.0)

    def _norm01(x):
        if x.size == 0:
            return x
        r = x.max() - x.min()
        return (x - x.min()) / r if r > 1e-9 else np.zeros_like(x)

    score = _norm01(v_peaks) - 0.4 * _norm01(v_ttp) - 0.4 * _norm01(widths)

    top_k = min(n_top, len(score))
    top_idx = np.argsort(score)[-top_k:]

    coords = list(
        zip(
            v_zz[top_idx].tolist(),
            v_rr[top_idx].tolist(),
            v_cc[top_idx].tolist(),
        )
    )
    curves = v_curves[top_idx]

    slices_used = sorted({int(v_zz[i]) for i in top_idx})
    print(f"[AIF] Global top-{top_k} candidates from slices: {slices_used}")
    gates["n_selected"] = int(top_k)
    return coords, curves, gates


AIF_WINNER_MODES = ("earliest_t0", "medoid", "robust")


def _medoid_index(curves, candidates):
    """
    Index (into `curves`) of the candidate closest in shape to all the others.

    Peak-normalised first, so the medoid is chosen on curve shape rather than
    on amplitude -- amplitude cancels under rCBF normalisation anyway, and
    letting it in would just re-select the brightest voxel.
    """
    idx = np.flatnonzero(candidates)
    if idx.size == 0:
        return None
    if idx.size == 1:
        return int(idx[0])
    sub = np.asarray(curves, dtype=float)[idx]
    peaks = np.maximum(sub.max(axis=1, keepdims=True), 1e-12)
    norm = sub / peaks
    d = np.linalg.norm(norm[:, None, :] - norm[None, :, :], axis=2)
    return int(idx[int(np.argmin(d.sum(axis=1)))])


def _select_winner(mode, curves, coords, fit_temp, good_fit, TR, time,
                   resharpen=True, gate_final=False, fit_method="legacy"):
    """
    Choose the single arterial curve the pipeline will deconvolve against.

    Three rules, because the original one is indefensible and replacing it
    silently would invalidate every stored result.

    `earliest_t0` -- the shipped rule, kept as the default: among candidates
    that pass the fit gate, take the one with the smallest fitted onset. It is
    the minimum of an order statistic over roughly thirty noisy fits, so it
    does not estimate the true onset, it estimates the left tail of the fitting
    error. On this cohort the resulting input function is systematically early:
    sweeping a synthetic delay, 68 of 81 studies agreed better with the
    reference when the bolus was moved 1-3 s later. It is also the rule the
    published numbers were produced with, which is the only reason it is still
    the default.

    `medoid` -- the candidate whose peak-normalised shape is closest to all the
    others. A central statistic instead of an extreme one, still an actually
    observed voxel, so the selected coordinate stays meaningful and nothing
    downstream changes.

    `robust` -- align the passing candidates on their peaks and take a trimmed
    mean, then re-fit the gamma-variate to that aggregate. Averages away the
    per-voxel noise the extreme rule was selecting on. There is no single
    source voxel, so the medoid's coordinate is recorded as representative.

    Returns (params, curve, coord, info).
    """
    mode = str(mode or "earliest_t0")
    if mode not in AIF_WINNER_MODES:
        raise ValueError(
            f"aif_winner must be one of {AIF_WINNER_MODES}, got {mode!r}"
        )

    info = {"winner": mode, "n_candidates": int(np.count_nonzero(good_fit))}
    info["medoid_index"] = None

    if mode == "earliest_t0":
        t0_vals = fit_temp[:, 0].copy()
        t0_vals[~good_fit] = np.inf
        i = int(np.argmin(t0_vals))
        return fit_temp[i].copy(), curves[i].astype(float), coords[i], info

    med = _medoid_index(curves, good_fit)
    info["medoid_index"] = None if med is None else int(med)
    if med is None:                      # nothing passed; caller already warned
        t0_vals = fit_temp[:, 0].copy()
        t0_vals[~good_fit] = np.inf
        i = int(np.argmin(t0_vals))
        info["winner"] = "earliest_t0 (no candidate to aggregate)"
        return fit_temp[i].copy(), curves[i].astype(float), coords[i], info

    if mode == "medoid":
        info["medoid_coord"] = [int(x) for x in coords[med]]
        return (fit_temp[med].copy(), curves[med].astype(float),
                coords[med], info)

    # ---- robust -----------------------------------------------------------
    sel = np.asarray(curves, dtype=float)[np.flatnonzero(good_fit)]
    agg, shifts = _align_and_average(sel)
    info["medoid_coord"] = [int(x) for x in coords[med]]
    info["align_shifts_frames"] = [int(x) for x in shifts]

    nT = len(time)
    weights = 0.01 + np.exp(-agg)
    TTP = max(0, min(int(np.argmax(agg)), nT - 1))
    weights[TTP] /= 10.0
    if TTP - 1 >= 0:
        weights[TTP - 1] /= 5.0
    if TTP + 1 < nT:
        weights[TTP + 1] /= 2.0

    if str(fit_method) == "profiled":
        # The peak-normalised fit with the amplitude profiled out, on the
        # first-pass window -- the domain the gamma-variate models. One
        # configuration, no QC arbitration: this isolates the fitter from
        # the gate, so an ablation can tell which of the two is doing the
        # work. `aif_fallback="hierarchical"` is what tries other windows.
        fp = aif_fit.first_pass_end(agg)
        r = aif_fit.fit_gamma_variate(agg[:fp], time[:fp])
        if r is None:
            print("[AIF] profiled aggregate fit failed; using the medoid.")
            info["winner"] = "medoid (profiled fit failed)"
            return (fit_temp[med].copy(), curves[med].astype(float),
                    coords[med], info)
        info["fit_method"] = "profiled"
        info["profiled"] = {"t0": r.t0, "tp": r.tp, "alpha": r.alpha,
                            "A": r.A, "nrmse": r.nrmse,
                            "peak_ratio": r.peak_ratio,
                            "saturated": list(r.saturated),
                            "window_frames": int(fp)}
        return np.asarray(r.legacy, float), agg, coords[med], info

    try:
        params = np.asarray(
            fitGV_peak1(agg.copy(), weights.copy(), TR, time,
                        resharpen=resharpen), dtype=float
        )
        # Two refinement passes, seeded from the shape the passing candidates
        # agreed on. Full convergence is unnecessary: the aggregate is far
        # smoother than any single voxel, so the fit is already well posed.
        a0 = float(np.median(fit_temp[good_fit, 1]))
        b0 = float(np.median(fit_temp[good_fit, 2]))
        for _ in range(2):
            bat = find_params_bat_optim(
                agg, weights, [a0, b0], params[0], params[3], TR, time
            )
            ab = find_params_alpha_beta_optim(
                agg, weights, bat, a0, b0, TR, time
            )
            params[0], params[3] = float(bat[0]), float(bat[1])
            params[1], params[2] = float(ab[0]), float(ab[1])
        params[1] = float(np.clip(params[1], *ALPHA_RANGE))
        params[2] = float(np.clip(params[2], *BETA_RANGE))

        # The same degeneracy gate the candidates were held to, applied to
        # the aggregate that is actually shipped. Candidate fits sitting on a
        # parameter bound are rejected above; the refinement below re-fits
        # the aggregate and the clip two lines up can put it right back on
        # one, with nothing downstream to notice. On this cohort 10 of 81
        # studies ship an AIF with alpha pinned at 15 and beta at 0.3, and 9
        # of the 10 are reported not suspect -- they are the same studies
        # whose absolute CBF and CBV sit furthest from the reference. A fit
        # on its bound has converged to the edge of the feasible set, not to
        # a gamma-variate, so fall back to the medoid candidate, which did
        # pass the gate.
        if gate_final:
            pinned = (
                params[1] <= ALPHA_RANGE[0] + BOUND_TOL
                or params[1] >= ALPHA_RANGE[1] - BOUND_TOL
                or params[2] <= BETA_RANGE[0] + BOUND_TOL
                or params[2] >= BETA_RANGE[1] - BOUND_TOL
            )
            if pinned:
                print(f"[AIF] aggregate fit pinned on a shape bound "
                      f"(alpha={params[1]:.3f}, beta={params[2]:.3f}); "
                      f"using the medoid candidate instead.")
                info["winner"] = "medoid (aggregate fit on bound)"
                info["aggregate_on_bound"] = True
                return (fit_temp[med].copy(), curves[med].astype(float),
                        coords[med], info)
    except Exception as exc:
        print(f"[AIF] robust aggregate fit failed ({exc}); using the medoid.")
        info["winner"] = "medoid (robust fit failed)"
        return (fit_temp[med].copy(), curves[med].astype(float),
                coords[med], info)

    return params, agg, coords[med], info


def _fit_aif_global(coords, curves, savepath, TR, gates=None, resharpen=True,
                    gate_final=False,
                    winner="earliest_t0", fit_method="legacy",
                    final_qc=False, fallback="none"):
    """
    Run GV fitting on globally-selected AIF candidate voxels.

    `winner` picks which passing candidate becomes the AIF; see
    `_select_winner` for the three rules and why the weakest is still
    the default.
    """
    curves = np.asarray(curves, float)
    # A single non-finite sample anywhere in the pool propagates through
    # every reduction below and surfaces as an opaque numpy error several
    # stages later. Replacing them is not a judgement about the data -- the
    # quality gate still sees a curve that does not look arterial and
    # rejects it -- it is what lets the gate be the thing that decides.
    n_nonfinite = int(np.count_nonzero(~np.isfinite(curves)))
    if n_nonfinite:
        print(f"[AIF] WARNING: {n_nonfinite} non-finite sample(s) in the "
              f"candidate curves; replaced with zero before fitting.")
        curves = np.nan_to_num(curves, nan=0.0, posinf=0.0, neginf=0.0)
        if gates is not None:
            gates = dict(gates)
            gates["n_nonfinite_samples"] = n_nonfinite

    nT = curves.shape[1]
    time = np.arange(nT) * TR
    n = len(coords)

    fit_params = np.zeros((n, 4), dtype=float)

    print(f"[AIF] Global GV fitting: {n} candidates...")
    for i in range(n):
        curve = curves[i].astype(float)
        weights = 0.01 + np.exp(-curve)
        TTP = int(np.argmax(curve))
        TTP = max(0, min(TTP, nT - 1))
        weights[TTP] /= 10.0
        if TTP - 1 >= 0:
            weights[TTP - 1] /= 5.0
        if TTP + 1 < nT:
            weights[TTP + 1] /= 2.0
        fit_params[i] = fitGV_peak1(curve.copy(), weights.copy(), TR, time,
                                    resharpen=resharpen)

    valid_ab = (fit_params[:, 1] > 0) & (fit_params[:, 2] > 0)
    if valid_ab.sum() > 0:
        avg_alpha = float(np.mean(fit_params[valid_ab, 1]))
        avg_beta = float(np.mean(fit_params[valid_ab, 2]))
    else:
        avg_alpha, avg_beta = 5.0, 1.5
    print(f"[AIF] Initial avg_alpha={avg_alpha:.3f}, avg_beta={avg_beta:.3f}")

    fit_bat = np.zeros((n, 2), dtype=float)
    fit_ab = np.zeros((n, 2), dtype=float)
    fit_temp = fit_params.copy()

    print(
        f"[AIF] Starting refinement loop (max {MAX_REFINEMENT_ITERS} iterations)..."
    )
    for nTrue in range(1, MAX_REFINEMENT_ITERS + 1):
        for i in range(n):
            curve = curves[i].astype(float)
            weights = 0.01 + np.exp(-curve)
            TTP = int(np.argmax(curve))
            TTP = max(0, min(TTP, nT - 1))
            weights[TTP] /= 10.0
            if TTP - 1 >= 0:
                weights[TTP - 1] /= 5.0
            if TTP + 1 < nT:
                weights[TTP + 1] /= 2.0
            try:
                fit_bat[i] = find_params_bat_optim(
                    curve,
                    weights,
                    [avg_alpha, avg_beta],
                    fit_temp[i, 0],
                    fit_temp[i, 3],
                    TR,
                    time,
                )
                fit_ab[i] = find_params_alpha_beta_optim(
                    curve,
                    weights,
                    fit_bat[i],
                    avg_alpha,
                    avg_beta,
                    TR,
                    time,
                )
            except Exception:
                pass
            fit_temp[i, 0] = fit_bat[i, 0]
            fit_temp[i, 3] = fit_bat[i, 1]
            fit_temp[i, 1] = fit_ab[i, 0]
            fit_temp[i, 2] = fit_ab[i, 1]

        # Clamp to physiological ranges to prevent alternating-fit runaway
        fit_temp[:, 1] = np.clip(fit_temp[:, 1], *ALPHA_RANGE)
        fit_temp[:, 2] = np.clip(fit_temp[:, 2], *BETA_RANGE)

        valid_ab = (fit_temp[:, 1] > 0) & (fit_temp[:, 2] > 0)
        if valid_ab.sum() > 0:
            avg_alpha = float(np.mean(fit_temp[valid_ab, 1]))
            avg_beta = float(np.mean(fit_temp[valid_ab, 2]))

        if nTrue % 10 == 0:
            print(
                f"[AIF] refinement iter {nTrue}: avg_alpha={avg_alpha:.3f}, avg_beta={avg_beta:.3f}"
            )

    print(
        f"[AIF] Reached MAX_REFINEMENT_ITERS={MAX_REFINEMENT_ITERS}, stopping."
    )

    # Compute per-voxel fit residual (MSE between measured curve and GV fit)
    residuals = np.zeros(n)
    for i in range(n):
        gv = GVfunction_peak1(fit_temp[i], TR, time)
        residuals[i] = float(np.mean((curves[i].astype(float) - gv) ** 2))

    # Keep voxels whose residual is below 2× the median — rejects badly-fit curves
    med_resid = float(np.median(residuals))
    resid_ok = residuals < 2.0 * med_resid

    # Fit sanity gate. The residual gate alone is relative to the candidate
    # set, so when most candidates fit poorly a degenerate solution can still
    # pass it. These checks are absolute.
    peak_meas = np.asarray(curves, dtype=float).max(axis=1)
    peak_fit = np.array(
        [
            float(GVfunction_peak1(fit_temp[i], TR, time).max())
            for i in range(n)
        ]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        peak_ratio = np.where(peak_meas > 0, peak_fit / peak_meas, 0.0)

    amp_ok = (peak_ratio >= PEAK_RATIO_RANGE[0]) & (
        peak_ratio <= PEAK_RATIO_RANGE[1]
    )
    alpha_ok = (fit_temp[:, 1] > ALPHA_RANGE[0] + BOUND_TOL) & (
        fit_temp[:, 1] < ALPHA_RANGE[1] - BOUND_TOL
    )
    beta_ok = (fit_temp[:, 2] > BETA_RANGE[0] + BOUND_TOL) & (
        fit_temp[:, 2] < BETA_RANGE[1] - BOUND_TOL
    )
    # t0 pinned at zero means the fit never located a bolus onset.
    t0_ok = fit_temp[:, 0] > BOUND_TOL

    sane = amp_ok & alpha_ok & beta_ok & t0_ok
    good_fit = resid_ok & sane
    fit_gate_failed = False

    if good_fit.sum() == 0:
        # Nothing passed. Fall back to residual-only so the pipeline still
        # produces a result, but say so loudly: the AIF is not trustworthy.
        print(
            "[AIF] WARNING: no candidate passed the fit sanity gate "
            f"(amp={int(amp_ok.sum())}, alpha={int(alpha_ok.sum())}, "
            f"beta={int(beta_ok.sum())}, t0={int(t0_ok.sum())} of {n}). "
            "Falling back to residual gate only — treat this AIF as suspect."
        )
        good_fit = resid_ok if resid_ok.sum() else np.ones(n, dtype=bool)
        fit_gate_failed = True

    print(
        f"[AIF] Fit quality: {int(good_fit.sum())}/{n} voxels pass "
        f"(residual={int(resid_ok.sum())}, sanity={int(sane.sum())}, "
        f"median MSE={med_resid:.4f})"
    )
    if int(sane.sum()) < n:
        print(
            f"[AIF] Rejected as degenerate: {int((~amp_ok).sum())} on amplitude, "
            f"{int((~alpha_ok).sum())} on alpha bound, "
            f"{int((~beta_ok).sum())} on beta bound, "
            f"{int((~t0_ok).sum())} on t0"
        )

    final_params, final_conc, best_coord, winner_info = _select_winner(
        winner, curves, coords, fit_temp, good_fit, TR, time,
        resharpen=resharpen, gate_final=gate_final, fit_method=fit_method,
    )

    gv_curve = GVfunction_peak1(final_params, TR, time)

    # ------------------------------------------------------------------
    # Final-AIF quality control and the fallback hierarchy.
    #
    # Everything above decides which arterial curve to fit. This decides
    # whether the fit is usable, which is a separate question and one the
    # pipeline has never asked: the candidate gate rejects a degenerate
    # candidate fit, and the aggregate that replaces all of them is held to
    # nothing. With `final_qc` off, nothing here runs and nothing changes.
    # ------------------------------------------------------------------
    med_index = winner_info.get("medoid_index")

    qc_record = None
    if final_qc:
        sat = []
        if (final_params[1] <= ALPHA_RANGE[0] + BOUND_TOL
                or final_params[1] >= ALPHA_RANGE[1] - BOUND_TOL):
            sat.append("alpha_at_bound")
        if (final_params[2] <= BETA_RANGE[0] + BOUND_TOL
                or final_params[2] >= BETA_RANGE[1] - BOUND_TOL):
            sat.append("beta_at_bound")
        prof = winner_info.get("profiled")
        if prof is not None:
            sat = list(prof.get("saturated", []))

        fb = str(fallback or "none")
        if fb == "none":
            # Record the verdict on the curve that is shipping and stop.
            # Running the hierarchy with every rung disabled would reach
            # level 4 and report the study "flagged", which is a statement
            # about the fallback having nowhere to go rather than about the
            # arterial curve.
            ok1, why1, m1 = aif_fit.qc_final_fit(
                gv_curve, np.asarray(final_conc, float), time,
                params=final_params, saturated=sat)
            sel = {"method": "aggregate_fit", "fallback_level": 1,
                   "flagged": False, "qc_ok": bool(ok1),
                   "qc_reasons": list(why1), "measurements": m1,
                   "levels": [{"level": 1, "method": "aggregate_fit",
                               "ok": bool(ok1), "reasons": list(why1)}],
                   "qc_aggregate_fit": {"ok": bool(ok1),
                                        "reasons": list(why1),
                                        "measurements": m1}}
        else:
            sel = aif_fit.select_final_aif(
                np.asarray(final_conc, float), time,
                shipped_curve=gv_curve, shipped_params=final_params,
                shipped_saturated=sat,
                enable_refit=(fb == "hierarchical"),
                enable_measured=(fb in ("measured", "hierarchical")),
            )

        qc_record = {
            "method": sel["method"],
            "fallback_level": int(sel["fallback_level"]),
            "flagged": bool(sel["flagged"]),
            "qc_ok": bool(sel["qc_ok"]),
            "qc_reasons": list(sel["qc_reasons"]),
            "levels": sel["levels"],
            "aggregate_fit_qc": (
                None if sel.get("qc_aggregate_fit") is None else
                {"ok": sel["qc_aggregate_fit"]["ok"],
                 "reasons": sel["qc_aggregate_fit"]["reasons"],
                 "measurements": _jsonable(
                     sel["qc_aggregate_fit"]["measurements"])}),
            "refit": _jsonable(sel.get("refit")),
            "measured": _jsonable(sel.get("measured")),
            "arterial": _jsonable(sel.get("measurements")),
            "fallback_setting": fb,
            "fit_method": str(fit_method),
        }

        if fb == "none":
            # Record only. The curve is unchanged, so a cohort can be scored
            # for how often the gate would fire without any result moving.
            print(f"[AIF] final QC: {'PASS' if sel['qc_ok'] else 'FAIL'}"
                  + ("" if sel["qc_ok"] else
                     " -- " + "; ".join(sel["qc_reasons"][:3]))
                  + "  (recording only; aif_fallback='none')")
        elif fb == "medoid":
            # The shipped gate_final behaviour, reached through the QC
            # battery instead of the bound check alone.
            if not sel["qc_ok"] and med_index is not None:
                print("[AIF] final QC failed; using the medoid candidate.")
                final_params = fit_temp[med_index].copy()
                final_conc = curves[med_index].astype(float)
                best_coord = coords[med_index]
                gv_curve = GVfunction_peak1(final_params, TR, time)
                qc_record["method"] = "medoid"
                qc_record["fallback_level"] = 2
                winner_info["winner"] = f"{winner_info['winner']} -> medoid (final QC)"
        else:
            if sel["method"] != "aggregate_fit":
                gv_curve = np.asarray(sel["curve"], float)
                if sel.get("params") is not None:
                    final_params = np.asarray(sel["params"], float)
                print(f"[AIF] final QC: fell back to '{sel['method']}' "
                      f"(level {sel['fallback_level']})"
                      + (" -- FLAGGED" if sel["flagged"] else ""))
                winner_info["winner"] = (
                    f"{winner_info['winner']} -> {sel['method']}")
            else:
                print("[AIF] final QC: PASS")

    print(
        f"[AIF] Winner rule {winner_info['winner']} over "
        f"{winner_info['n_candidates']} candidates -> {best_coord}: "
        f"measured peak={float(final_conc.max()):.1f} HU  "
        f"GV peak={float(gv_curve.max()):.1f} HU  t0={float(final_params[0]):.2f}s"
    )

    # Diagnostic: AIF curve + fit
    fig, ax = plt.subplots(figsize=(8, 4))
    for curve in curves:
        ax.plot(time, curve, color="steelblue", alpha=0.2, linewidth=0.8)
    ax.plot(
        time,
        final_conc,
        "bo",
        markersize=5,
        label=f"Selected (z={best_coord[0]})",
    )
    ax.plot(time, gv_curve, "k-", linewidth=2.5, label="GV fit")
    t0, alpha, beta, A = final_params
    ax.set_title(
        f"AIF  t0={t0:.2f}s  α={alpha:.2f}  β={beta:.2f}  A={A:.3f}\n"
        f"peak={np.max(gv_curve):.3f}  integral={trapezoid(gv_curve, time):.3f}"
    )
    ax.set_xlabel("Time [s]")
    ax.legend()
    plt.tight_layout()
    # Diagnostics are optional: an in-memory caller passes no save path.
    if savepath:
        plt.savefig(f"{savepath}/aif_curve.png", dpi=150)
    plt.close()

    params_dict = {
        "t0_s": float(final_params[0]),
        "alpha": float(final_params[1]),
        "beta": float(final_params[2]),
        "A": float(final_params[3]),
        "peak_gv": float(np.max(gv_curve)),
        "integral_gv": float(trapezoid(gv_curve, time)),
        "peak_measured": float(np.max(final_conc)),
        "integral_measured": float(trapezoid(final_conc, time)),
        "TR_s": float(TR),
        "nT": int(nT),
        "best_coord": [int(x) for x in best_coord],
        "winner_rule": winner_info,
    }

    if qc_record is not None:
        params_dict["final_qc"] = qc_record

        # When the hierarchy ships something other than a gamma-variate,
        # there are no shape parameters to report, and leaving the rejected
        # fit's in place means a reader filtering on `alpha` reads a curve
        # that was thrown away. `peak_gv`, `integral_gv` and
        # `aif_final_method` already describe what shipped; these now do
        # too, by saying nothing.
        if qc_record["method"] in ("measured", "flagged"):
            for k in ("t0_s", "alpha", "beta", "A"):
                params_dict[k] = None
            params_dict["shape_parameters_apply_to"] = (
                "none: the shipped curve is not a gamma-variate")

        params_dict["aif_final_method"] = qc_record["method"]
        params_dict["aif_final_fallback_level"] = qc_record["fallback_level"]
        params_dict["aif_final_qc_ok"] = qc_record["qc_ok"]
        params_dict["aif_final_flagged"] = qc_record["flagged"]

    # Quality record. The pipeline still returns an AIF when these checks
    # fail -- refusing outright would strand a whole batch -- but the run is
    # marked suspect so downstream results are not read as if they were sound.
    if gates:
        params_dict["gates"] = gates

        # One top-level field naming the method that actually produced this
        # AIF, so a cohort can be filtered without walking into gates. A run
        # that asked for anatomical selection and fell back reads as
        # "global_arterial_score (fallback from external_mask)", never as a
        # clean anatomical result.
        fallback = gates.get("fallback")
        selection = gates.get("mode", "unknown")
        if fallback:
            selection = f"{fallback['to']} (fallback from {fallback['from']})"
        params_dict["aif_selection"] = selection
        params_dict["used_fallback"] = bool(fallback)

        # A run is suspect if any of the things that make an AIF trustworthy
        # had to be given up: its timing, the gate that enforces that timing,
        # the shape of the fit, or the smoothness requirement that separates a
        # bolus from noise. Barnes-type studies clear the timing check and fail
        # every other one, so keying the verdict on lead time alone lets them
        # through.
        #
        # A fallback is deliberately NOT a suspect reason. Voxel scoring is a
        # method in its own right and the curve it returns still passes every
        # gate below; what changed is which method ran, which `used_fallback`
        # records separately. Folding it in here would mark a usable run as a
        # failed fit.
        reasons = []
        if fit_gate_failed:
            reasons.append("no candidate passed the fit sanity gate")
        # The shipped flag's blind spot: nine of the ten studies whose final
        # fit sits on a shape bound are reported not suspect, because
        # nothing between the candidate gate and the output looks at the
        # aggregate. When the final QC battery has run, its verdict counts.
        if qc_record is not None:
            if qc_record.get("flagged"):
                reasons.append("final AIF flagged: no usable arterial curve")
            elif not qc_record.get("qc_ok"):
                agg_qc = qc_record.get("aggregate_fit_qc") or {}
                why = agg_qc.get("reasons") or qc_record.get("qc_reasons") or []
                reasons.append("final AIF failed QC: " + "; ".join(why[:3]))
        # A fallback that passed QC is deliberately NOT a suspect reason,
        # for the same argument the selection fallback above is not: the
        # curve that ships cleared every check, and what changed is which
        # method produced it. `aif_final_method` and
        # `aif_final_fallback_level` record that separately, so a cohort can
        # be filtered on it without conflating "a different method ran" with
        # "the arterial curve is not trustworthy".
        if gates.get("lead_gate_dropped"):
            reasons.append("lead-time gate dropped")
        if gates.get("smoothness_relaxed"):
            reasons.append("smoothness threshold relaxed")

        tissue_ttp = gates.get("tissue_ttp")
        if tissue_ttp is not None:
            lead = (float(tissue_ttp) - int(np.argmax(final_conc))) * TR
            in_range = AIF_LEAD_RANGE_S[0] <= lead <= AIF_LEAD_RANGE_S[1]
            params_dict["lead_time_s"] = float(lead)
            if not in_range:
                reasons.append("lead time out of range")
            verdict = "OK" if in_range else "OUT OF RANGE"
            print(
                f"[AIF] QC: selected voxel leads the parenchymal peak by "
                f"{lead:.1f}s -- {verdict} "
                f"(expected {AIF_LEAD_RANGE_S[0]:.0f}-"
                f"{AIF_LEAD_RANGE_S[1]:.0f}s)"
            )

        # Set unconditionally. Previously these keys only appeared when a
        # parenchymal reference was available, so a study with no tissue_ttp
        # produced a record with no verdict at all and read as clean.
        params_dict["suspect"] = bool(reasons)
        params_dict["suspect_reasons"] = reasons
        if params_dict["suspect"]:
            print(
                "[AIF] WARNING: AIF is SUSPECT -- "
                + "; ".join(reasons)
                + ". CBF scale and Tmax from this study should not be "
                "trusted."
            )

    if savepath:
        with open(f"{savepath}/aif_params.json", "w") as f:
            json.dump(params_dict, f, indent=2)

    print("[AIF] Final parameters:", params_dict)

    return {
        "parameters": final_params,
        "gv": gv_curve,
        "time": time,
        "conc": final_conc,
        # The quality record travels with the curve, not only into the JSON
        # on disk, so an in-memory caller -- the synthetic harness, a test,
        # a notebook -- can see which rung of the hierarchy produced this
        # AIF without parsing a file the caller may never have asked for.
        "final_qc_record": qc_record,
        "params": params_dict,
    }


def _parenchymal_reference(conc, mask, vessels):
    """
    Peak frame and peak amplitude of the parenchyma.

    These are the two things a candidate AIF is measured against: it must
    arrive earlier than the tissue it supplies, and it must be substantially
    brighter. Vessels are excluded so the reference reflects tissue rather
    than the arteries the AIF is drawn from. Returns (None, None) when there
    is no parenchyma to average, in which case both gates are skipped.
    """
    parenchyma = mask & ~vessels if vessels is not None else mask
    if not parenchyma.any():
        parenchyma = mask
    if not parenchyma.any():
        return None, None
    curve = np.array(
        [float(conc[..., t][parenchyma].mean()) for t in range(conc.shape[-1])]
    )
    return int(np.argmax(curve)), float(curve.max())


def DSC_aif(mask, conc, vessels, savepath=None, mode="voxel", TR=None,
            aif_mask=None, winner="earliest_t0", fit_resharpen=True,
            gate_final_fit=False, fit_method="legacy", final_qc=False,
            fallback="none"):
    """
    Fit the arterial input function from the concentration series.

    Scores every brain voxel for arterial character (early, narrow, high peak),
    restricted to the vessel mask when it is large enough, then fits a
    gamma-variate to the best candidates. Candidates must also clear two
    physiological gates: a peak amplitude blood can actually reach, and a
    lead time ahead of the parenchymal peak.

    Returns a dict with keys 'gv' (fitted curve), 'time' and 'TR'.
    """

    # TR must come from the caller, which measures it. The fallback exists so
    # a direct call without timing is obviously wrong rather than subtly so.
    TR = float(TR) if TR else FALLBACK_TR
    tissue_ttp, tissue_peak = _parenchymal_reference(conc, mask, vessels)
    if tissue_ttp is not None:
        print(
            f"[AIF] Parenchymal peak {tissue_peak:.1f} HU at frame "
            f"{tissue_ttp} ({tissue_ttp * TR:.1f}s); AIF must lead it "
            f"by {AIF_LEAD_RANGE_S[0]:.0f}-{AIF_LEAD_RANGE_S[1]:.0f}s and "
            f"exceed {REGION_MIN_PEAK_RATIO:.0f}x its amplitude"
        )

    # Region mode requires candidates to be connected structures of
    # plausible size whose mean curve is smooth, which is the more principled
    # construction and produces far more informative failure flags. It is not
    # the default: measured against the commercial reference on the current
    # cohort it scores slightly lower than voxel scoring, and its threshold
    # ladders are not yet tuned for this resolution. Voxel scoring also acts
    # as the fallback whenever no region survives.
    coords, curves, gates = (None, None, None)
    if str(mode).lower() == "region":
        coords, curves, gates = _region_candidates(
            conc,
            mask,
            vessel_mask=vessels,
            tissue_ttp=tissue_ttp,
            tissue_peak=tissue_peak,
            TR=TR,
        )
    elif str(mode).lower() == "hybrid":
        # Pre-select, cluster, aggregate robustly, then pick between the
        # survivors by residue behaviour rather than curve appearance.
        coords, curves, gates = _hybrid_candidates(
            conc,
            mask,
            vessel_mask=vessels,
            tissue_ttp=tissue_ttp,
            tissue_peak=tissue_peak,
            TR=TR,
        )
    elif str(mode).lower() == "cluster":
        # Unsupervised selection on curve shape. Returns a single candidate --
        # the mean curve of the final cluster -- so no weighted ranking is
        # involved at any point. Falls back to voxel scoring like region mode
        # when nothing survives.
        coords, curves, gates = _cluster_candidates(
            conc,
            mask,
            vessel_mask=vessels,
            tissue_ttp=tissue_ttp,
            tissue_peak=tissue_peak,
            TR=TR,
        )

    # An externally supplied arterial mask replaces candidate *selection*
    # only. Everything after this point -- curve extraction, the
    # gamma-variate fit, TR handling -- is unchanged, so the comparison
    # isolates where the AIF is taken from.
    mask_fallback = None
    if aif_mask is not None:
        supplied = np.asarray(aif_mask).astype(bool)
        sel = supplied & np.asarray(mask).astype(bool)
        coords = np.argwhere(sel)
        if len(coords) == 0:
            # Vessel segmentation does not always land inside the brain mask:
            # on this cohort it returned nothing arterial in four studies and
            # lost every voxel to the intersection in a fifth. Refusing here
            # strands those studies entirely, so fall back to voxel scoring --
            # the method used before anatomical selection existed -- and record
            # that the result did not come from the mask that was asked for.
            mask_fallback = {
                "from": "external_mask",
                "to": "global_arterial_score",
                "reason": ("supplied aif_mask is empty"
                           if not supplied.any() else
                           "supplied aif_mask selects no brain voxels"),
                "n_supplied": int(supplied.sum()),
            }
            print(f"[AIF] WARNING: {mask_fallback['reason']} "
                  f"({mask_fallback['n_supplied']} voxels supplied, 0 inside the "
                  f"brain mask). Falling back to voxel scoring; this study is "
                  f"not an anatomical-AIF result.")
        else:
            # conc is (Z, Y, X, T), so boolean indexing on the spatial axes
            # yields (n_voxels, nT) directly -- the same layout the scorer
            # produces and the fitter expects.
            curves = conc[sel]
            n_all = len(coords)
            if n_all > N_TOP_AIF:
                # Fitting a gamma-variate per voxel is the expensive step, and
                # a labelled vessel can hold hundreds. Keep the strongest,
                # which are the least partial-volumed within an already-correct
                # region.
                keep = np.argsort(curves.max(axis=1))[::-1][:N_TOP_AIF]
                coords, curves = coords[keep], curves[keep]
            gates = {"mode": "external_mask", "n_candidates": int(len(coords)),
                     "n_in_mask": int(n_all)}
            print(f"[AIF] external mask: {n_all} arterial voxels, "
                  f"fitting the strongest {len(coords)}")

    if gates is None:
        coords, curves, gates = _global_arterial_score(
            conc,
            mask,
            n_top=N_TOP_AIF,
            vessel_mask=vessels,
            tissue_ttp=tissue_ttp,
            TR=TR,
        )
        if mask_fallback is not None:
            # Stamped into gates so it reaches aif_params.json, and read again
            # in _fit_aif_global to mark the run suspect.
            gates["fallback"] = mask_fallback

    if len(coords) is not None and len(coords) == 0:
        # No candidate survived any gate. Raising here strands the
        # examination, which is the one outcome the fallback hierarchy
        # exists to replace: its fourth level is "flag this examination and
        # ship the best curve available", and an exception never reaches it.
        #
        # So when a fallback is configured, a last-resort pool is built from
        # the parenchymal mean curve -- the only curve the volume still
        # offers -- and handed to the normal path. It will not pass quality
        # control (parenchyma peaks at a tenth of an artery) and the
        # examination will be flagged, which is the correct verdict stated
        # in the correct place. With no fallback configured the shipped
        # behaviour is unchanged.
        if not final_qc or str(fallback or "none") == "none":
            raise ValueError(
                "[AIF] No valid AIF candidates found in brain mask.")
        par = (np.asarray(mask, bool) & ~np.asarray(vessels, bool)
               if vessels is not None else np.asarray(mask, bool))
        if not par.any():
            par = np.asarray(mask, bool)
        if not par.any() or conc.shape[-1] < 2:
            raise ValueError(
                "[AIF] No valid AIF candidates and no parenchyma to fall "
                "back to.")
        def _frame_mean(t):
            v = np.asarray(conc[..., t][par], float)
            v = v[np.isfinite(v)]
            return float(v.mean()) if v.size else 0.0

        curve = np.array([_frame_mean(t) for t in range(conc.shape[-1])],
                         float)
        first = np.argwhere(par)[0]
        coords = [tuple(int(v) for v in first)]
        curves = curve[None, :]
        gates = dict(gates or {})
        gates.update({"no_candidates": True,
                      "last_resort": "parenchymal mean curve",
                      "n_candidates": 1})
        print("[AIF] WARNING: no arterial candidate survived any gate. "
              "Falling back to the parenchymal mean curve so the "
              "examination is flagged rather than abandoned.")

    print(f"[AIF] Candidate mode: {gates.get('mode', 'unknown')}")

    aif = _fit_aif_global(coords, curves, savepath, TR=TR, gates=gates,
                          resharpen=fit_resharpen,
                          gate_final=gate_final_fit,
                          winner=winner, fit_method=fit_method,
                          final_qc=final_qc, fallback=fallback)
    aif["TR"] = TR

    print(f"[AIF] Peak GV amplitude: {np.max(aif['gv']):.4f}")
    print(f"[AIF] AIF integral (trapz): {trapezoid(aif['gv']):.4f}")

    return aif


# ==============================================================================
#                   FITTING HELPER FUNCTIONS
# ==============================================================================


def sanitize_bounds(p0):
    p0 = np.asarray(p0, float)
    p0 = np.maximum(p0, 1e-6)
    lb = 0.1 * p0
    ub = 10.0 * p0
    too_close = ub - lb <= 1e-8
    ub[too_close] = lb[too_close] + 1e-6
    return lb, ub


def make_feasible_initial_guess(p0):
    p0 = np.asarray(p0, float)
    lb, ub = sanitize_bounds(p0)
    eps = 1e-6
    p0 = np.maximum(p0, lb + eps)
    p0 = np.minimum(p0, ub - eps)
    return p0, lb, ub


def fitGV_peak1(data, weights, TR, time, resharpen=True):
    """
    Gamma-variate fit of one curve.

    `resharpen` re-applies the peak weighting below. Every caller in this
    module has already sharpened the weights it passes in, and the residual
    is (model - data) / weights, so a smaller weight means more influence:
    applying it twice weights the peak sample 100:1 against the tail rather
    than the intended 10:1, and makes the profile asymmetric about the peak
    for no reason (the frame before gets 10x, the frame after 2x). The tail
    is where beta lives, and beta is AIF shape, which is the part of the AIF
    that does not cancel when CBF is normalised to its own brain median.

    True reproduces the shipped behaviour and is the default so that stored
    results stay reproducible; False applies the weighting once, as intended.
    """
    data = np.asarray(data, float)
    weights = np.asarray(weights, float)
    nT = data.shape[0]

    MCdata = np.max(data)
    TTPpos = int(np.argmax(data))
    TTPpos = max(0, min(TTPpos, nT - 1))

    if TTPpos > 0:
        idx = np.where(data[:TTPpos] <= 0.05 * MCdata)[0]
        last_idx = idx[-1] if idx.size > 0 else 0
    else:
        last_idx = 0

    t0_init = time[last_idx]
    alpha_init = 5.0
    TTPdata = time[TTPpos]
    beta_init = max((TTPdata - t0_init) / max(alpha_init, 1e-6), 1e-3)

    gv_for_A = GVfunction_peak1(
        [t0_init, alpha_init, beta_init, 1.0], TR, time
    )
    max_gv = np.max(gv_for_A)
    A_init = MCdata if max_gv <= 0 else MCdata / max_gv

    p0 = np.array([t0_init, alpha_init, beta_init, A_init], dtype=float)
    p0, lb, ub = make_feasible_initial_guess(p0)

    if resharpen:
        if 0 <= TTPpos < nT:
            weights[TTPpos] = max(weights[TTPpos] / 10.0, 1e-6)
        if TTPpos - 1 >= 0:
            weights[TTPpos - 1] = max(weights[TTPpos - 1] / 2.0, 1e-6)

    def obj(p):
        vec = GVfunction_peak1(p, TR, time)
        return (vec - data) / (weights + 1e-6)

    res = least_squares(
        obj,
        p0,
        bounds=(lb, ub),
        max_nfev=1000,
        xtol=1e-8,
        gtol=1e-8,
        ftol=1e-8,
    )
    return np.transpose(res.x)


def GVfunction_peak1(p, TR, time):
    t0, alpha, beta, A = p
    time = np.asarray(time, float)
    GV = np.zeros_like(time)
    mask = time > t0
    x = time[mask] - t0
    GV[mask] = A * (x**alpha) * np.exp(-x / max(beta, 1e-6))
    return GV


def fitGV_peak1_2(data, weights, param1, param2, t0, A, TR, time):
    data = np.asarray(data, float)
    weights = np.asarray(weights, float)
    nT = data.shape[0]

    MCdata = np.max(data)
    TTPpos = int(np.argmax(data))
    TTPpos = max(0, min(TTPpos, nT - 1))

    if TTPpos > 0:
        idx = np.where(data[:TTPpos] <= 0.05 * MCdata)[0]
        last_idx = idx[-1] if idx.size > 0 else 0
    else:
        last_idx = 0

    t0_init = time[last_idx] if t0 == 0 else t0

    if A == 0:
        gv_for_A = GVfunction_peak1_2([t0_init, 1.0], param1, param2, TR, time)
        max_gv = np.max(gv_for_A)
        A_init = MCdata if max_gv <= 0 else MCdata / max_gv
    else:
        A_init = A

    p0 = np.array([t0_init, A_init], dtype=float)
    p0, lb, ub = make_feasible_initial_guess(p0)

    def obj(p):
        vec = GVfunction_peak1_2(p, param1, param2, TR, time)
        return (vec - data) / (weights + 1e-6)

    res = least_squares(
        obj,
        p0,
        bounds=(lb, ub),
        max_nfev=1000,
        xtol=1e-8,
        gtol=1e-8,
        ftol=1e-8,
    )
    return np.transpose(res.x)


def GVfunction_peak1_2(p, param1, param2, TR, time):
    t0, A = p
    alpha = param1
    beta = param2
    time = np.asarray(time, float)
    GV = np.zeros_like(time)
    mask = time > t0
    x = time[mask] - t0
    GV[mask] = A * (x**alpha) * np.exp(-x / max(beta, 1e-6))
    return GV


def fitGV_peak1_1(data, weights, param1, param2, alpha, beta, TR, time):
    data = np.asarray(data, float)
    weights = np.asarray(weights, float)

    p0 = np.array([max(alpha, 1e-6), max(beta, 1e-6)], dtype=float)
    p0, lb, ub = make_feasible_initial_guess(p0)

    def obj(p):
        vec = GVfunction_peak1_1(p, param1, param2, TR, time)
        return (vec - data) / (weights + 1e-6)

    res = least_squares(
        obj,
        p0,
        bounds=(lb, ub),
        max_nfev=1000,
        xtol=1e-8,
        gtol=1e-8,
        ftol=1e-8,
    )
    return np.transpose(res.x)


def GVfunction_peak1_1(p, param1, param2, TR, time):
    alpha, beta = p
    t0 = param1
    A = param2
    time = np.asarray(time, float)
    GV = np.zeros_like(time)
    mask = time > t0
    x = time[mask] - t0
    GV[mask] = A * (x**alpha) * np.exp(-x / max(beta, 1e-6))
    return GV


def find_params_bat_optim(
    avg_test, avg_weights, fitParams_test, t0, A, TR, time
):
    param1 = fitParams_test[0]
    param2 = fitParams_test[1]
    return fitGV_peak1_2(
        avg_test, avg_weights, param1, param2, t0, A, TR, time
    )[0:2]


def find_params_alpha_beta_optim(
    avg_test, avg_weights, fitParams_test, alpha, beta, TR, time
):
    param1 = fitParams_test[0]
    param2 = fitParams_test[1]
    return fitGV_peak1_1(
        avg_test,
        avg_weights,
        param1,
        param2,
        alpha,
        beta,
        TR,
        time,
    )[0:2]
