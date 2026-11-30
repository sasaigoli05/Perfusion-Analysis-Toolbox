import numpy as np


def cal(cbv, cbf, mask, config=None, spacing_zyx=None):
    """
    MTT = CBV / CBF by the central volume theorem, zero outside the mask.

    The shipped rule divides voxelwise behind a denominator guard of 1e-6
    s^-1. That is 0.006 mL/100 g/min, roughly a ten-thousandth of normal grey
    matter, so a voxel at 1% of normal CBF passes the guard and ships an MTT a
    hundred times too large. On this cohort the consequence is visible in the
    agreement numbers: CBF correlates with the commercial reference at r =
    0.83 and CBV at 0.89, while their quotient manages 0.36, and Spearman
    (0.40) beating Pearson (0.34) is the signature of a few extreme voxels
    rather than a map that disagrees everywhere. Observed MTT reaches 10^5 s
    against a reference whose maximum is 69 s.

    Three optional guards, all off by default so the shipped behaviour and
    every stored result are unchanged:

    `mtt_cbf_floor`     a denominator floor in mL/100 g/min, which is where
                        the quotient's noise amplification actually bites.
                        Voxels below it are left at zero rather than given a
                        fabricated value.
    `mtt_clamp_s`       an upper bound in seconds. Cheaper than a floor and
                        blunter: it keeps the voxel and bounds its error.
    `mtt_presmooth_mm`  Gaussian FWHM applied to CBV and CBF before dividing.
                        Smoothing the inputs is not the same operation as
                        smoothing the quotient -- the ratio of two smoothed
                        maps is better conditioned than the smoothed ratio,
                        because the division never sees the noise.

    `spacing_zyx` is needed only for `mtt_presmooth_mm`; without it the
    smoothing falls back to isotropic voxels and says so by ignoring the
    physical scale, so callers that smooth should pass it.
    """
    floor_clin = float(getattr(config, "mtt_cbf_floor", 0.0) or 0.0)
    clamp_s = float(getattr(config, "mtt_clamp_s", 0.0) or 0.0)
    smooth_mm = float(getattr(config, "mtt_presmooth_mm", 0.0) or 0.0)

    cbv_u, cbf_u = np.asarray(cbv, float), np.asarray(cbf, float)
    if smooth_mm > 0:
        from scipy import ndimage as ndi
        sp = spacing_zyx if spacing_zyx is not None else (1.0, 1.0, 1.0)
        sigma = [smooth_mm / (2.3548 * float(s)) for s in sp]
        cbv_u = ndi.gaussian_filter(cbv_u, sigma)
        cbf_u = ndi.gaussian_filter(cbf_u, sigma)

    # The floor is stated in clinical units so it means something to read;
    # x6000 is the pipeline's own CBF conversion, exact at rho = kh = 1.
    guard = max(1e-6, floor_clin / 6000.0)

    mtt = np.zeros_like(cbv_u, dtype=float)
    valid = (mask > 0) & (cbf_u > guard)
    mtt[valid] = cbv_u[valid] / cbf_u[valid]
    if clamp_s > 0:
        np.clip(mtt, 0.0, clamp_s, out=mtt)
    return mtt
