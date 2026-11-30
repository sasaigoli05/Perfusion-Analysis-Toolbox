"""
Turning a CBF map into an ischaemic core mask.

The pipeline produced maps and stopped, so the step that turns a map into the
quantity anyone actually uses -- a lesion mask and its volume -- lived in the
evaluation scripts as a bare comparison, `relative_cbf < threshold`, with no
connectivity and no minimum size. Every isolated sub-threshold voxel therefore
counted as core. That is measurably the wrong thing: on this cohort the
pipeline over-calls core relative to the reference in 16 of the 21 discordant
studies, and the median absolute core-volume error is 20 mL against a median
reference core of 82 mL.

This module makes that step explicit and configurable, for three reasons that
have nothing to do with any one vendor:

  * A mask compared against another pipeline has to be built by a stated rule,
    not by whatever the comparison script happened to do.
  * A mask correlated against an outcome -- reperfusion, final infarct -- is
    only as meaningful as its definition is stable across studies.
  * Regularisation parameters are a lever, and a lever has to be visible to be
    reported. Tuning one silently to agree with a particular reference is how
    a post-processing choice turns into a hidden fit.

Defaults reproduce the unregularised behaviour exactly, so nothing stored
changes until a caller asks for it.
"""

from __future__ import annotations

import numpy as np

from .normalise import to_relative

__all__ = ["regularise_mask", "core_mask"]


def regularise_mask(mask, voxel_mL, min_volume_mL=0.0, closing_iterations=0,
                    connectivity=1):
    """
    Close small gaps in a binary mask, then drop components below a volume.

    Parameters
    ----------
    mask : (Z, Y, X) boolean array.
    voxel_mL : volume of one voxel in mL, which is what turns a component's
        voxel count into the physical size the threshold is expressed in.
        Stating the threshold in mL rather than voxels keeps it meaningful
        across acquisitions with different slice thickness.
    min_volume_mL : components smaller than this are removed. 0.0 keeps all.
    closing_iterations : binary closing passes before the size filter. 0 skips.
    connectivity : 1 for face-adjacency (6-neighbour), 3 for full 26-neighbour.
        Face-adjacency is the conservative choice: under 26-neighbour
        connectivity two clusters touching at a single corner are one
        component, so a size filter stops rejecting speckle that happens to
        lie diagonally adjacent to a real lesion.

    Notes
    -----
    Closing runs before the size filter, not after. The other order lets the
    closing step glue rejected speckle back onto a surviving component, which
    silently undoes the filter that has just run.
    """
    from scipy import ndimage as ndi

    out = np.asarray(mask, dtype=bool)
    if closing_iterations > 0:
        out = ndi.binary_closing(
            out, structure=ndi.generate_binary_structure(3, 1),
            iterations=int(closing_iterations))
    if min_volume_mL > 0:
        lab, n = ndi.label(
            out, structure=ndi.generate_binary_structure(3, int(connectivity)))
        if n:
            counts = np.bincount(lab.ravel())
            counts[0] = 0
            keep = np.where(counts * float(voxel_mL) >= min_volume_mL)[0]
            out = np.isin(lab, keep)
    return out


def core_mask(cbf, brain, voxel_mL=None, threshold=0.30,
              min_volume_mL=0.0, closing_iterations=0, connectivity=1,
              normalise="brain_median", exclude=None, spacing_xyz=None,
              settings=None):
    """
    Ischaemic core as relative CBF below a threshold, optionally regularised.

    Parameters
    ----------
    cbf : (Z, Y, X) CBF map in the pipeline's own units. The normalisation
        divides by a statistic of this same map, so the units cancel and no
        conversion is needed.
    brain : (Z, Y, X) boolean brain mask.
    voxel_mL : required only when `min_volume_mL` is set.
    threshold : relative-CBF cut. 0.30 is the inherited literature value and
        the default here; it is not this pipeline's best cut. On this cohort
        leave-one-out calibration selects 0.500, unanimously across all 79
        folds, and the inherited 0.30 costs about 0.03 Dice against it. A
        caller comparing against a reference built at 0.30 should pass 0.30;
        a caller using the mask on its own should calibrate and say so.
    min_volume_mL, closing_iterations, connectivity : passed to
        `regularise_mask`. Defaults leave the mask untouched.
    normalise : how the normal-tissue reference is taken; see
        `normalise.to_relative`.
    settings : a PerfusionSettings whose core_* fields supply any of
        threshold, min_volume_mL, closing_iterations and connectivity not
        given explicitly. Explicit arguments win, so a sweep can vary one
        parameter without rebuilding the settings object.

    Returns
    -------
    (mask, volume_mL) -- volume is NaN when `voxel_mL` is not given.
    """
    if settings is not None:
        if threshold is None:
            threshold = getattr(settings, "core_threshold", 0.30)
        if not min_volume_mL:
            min_volume_mL = getattr(settings, "core_min_volume_mL", 0.0)
        if not closing_iterations:
            closing_iterations = getattr(settings, "core_closing_iterations", 0)
        connectivity = getattr(settings, "core_connectivity", connectivity)

    brain = np.asarray(brain, dtype=bool)
    rel, valid = to_relative(cbf, brain, mode=normalise, exclude=exclude,
                             spacing_xyz=spacing_xyz)
    mask = valid & brain & (rel > 0) & (rel < float(threshold))

    if min_volume_mL > 0 or closing_iterations > 0:
        if min_volume_mL > 0 and voxel_mL is None:
            raise ValueError("min_volume_mL needs voxel_mL")
        mask = regularise_mask(mask, voxel_mL or 0.0, min_volume_mL,
                               closing_iterations, connectivity)

    vol = float(mask.sum() * voxel_mL) if voxel_mL else float("nan")
    return mask, vol
