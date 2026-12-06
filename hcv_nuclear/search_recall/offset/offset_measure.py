"""Flare-offset measurement shared by inject_offset.py and analyse_offset.py (nuclear_check.py measurement)."""
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter


def flare_peak_offset(path, rmax=1.0, smooth_arcsec=None):
    """Offset (arcsec) of the brightest positive difference-image residual within rmax of the stamp centre
    (diffphot's galaxy-peak re-centred position); 1-px Gaussian smoothing, 3x3 centroid refinement.
    Unlike flare_offset, this can return offsets up to rmax, so it can reject off-nuclear flares."""
    h = fits.open(path); sc = h[0].header["PIXSCALE"]
    # smoothing: 1 px by default; smooth_arcsec ~ aperture-matched filter (less prone to single-pixel noise peaks)
    sg = 1.0 if smooth_arcsec is None else max(1.0, smooth_arcsec / sc)
    diff = gaussian_filter(np.nan_to_num(h["DIFFERENCE"].data.astype(float)), sg)
    n = diff.shape[0]; c = (n - 1) / 2
    yy, xx = np.indices(diff.shape); rr = np.hypot(yy - c, xx - c) * sc
    py, px = np.unravel_index(np.where(rr <= rmax, diff, -np.inf).argmax(), diff.shape)
    sub = np.clip(diff[py - 1:py + 2, px - 1:px + 2], 0, None)
    if sub.shape != (3, 3) or sub.sum() <= 0:
        return np.hypot(py - c, px - c) * sc
    oy, ox = np.indices(sub.shape)
    return np.hypot(py - 1 + (sub * oy).sum() / sub.sum() - c, px - 1 + (sub * ox).sum() / sub.sum() - c) * sc


def flare_offset(path):
    """nuclear_check.py measurement on one stamp file."""
    h = fits.open(path); sc = h[0].header["PIXSCALE"]
    ref, diff = h["REFERENCE"].data.astype(float), h["DIFFERENCE"].data.astype(float)
    n = ref.shape[0]; c = (n - 1) / 2
    yy, xx = np.indices(ref.shape); rr = np.hypot(yy - c, xx - c) * sc
    sm = gaussian_filter(ref, 1.0)
    gy, gx = np.unravel_index(np.where(rr <= 0.5, sm, -np.inf).argmax(), sm.shape)
    sub = np.clip(sm[gy - 1:gy + 2, gx - 1:gx + 2] - sm[gy - 1:gy + 2, gx - 1:gx + 2].min(), 0, None)
    oy, ox = np.indices(sub.shape)
    gy, gx = gy - 1 + (sub * oy).sum() / sub.sum(), gx - 1 + (sub * ox).sum() / sub.sum()
    m = np.hypot(yy - gy, xx - gx) * sc <= 0.3
    pos = np.where(m, np.clip(gaussian_filter(diff, 1.0), 0, None), 0)
    # second measure: centroid of the positive residual within 0.3" of the STAMP CENTRE (diffphot's galaxy-peak
    # re-centred position, the same position the photometry is measured at)
    mc = rr <= 0.3
    pc = np.where(mc, np.clip(gaussian_filter(diff, 1.0), 0, None), 0)
    cen = np.hypot((pc * yy).sum() / pc.sum() - c, (pc * xx).sum() / pc.sum() - c) * sc if pc.sum() > 0 else np.nan
    if pos.sum() <= 0:
        return np.nan, np.hypot(gy - c, gx - c) * sc, cen
    fy, fx = (pos * yy).sum() / pos.sum(), (pos * xx).sum() / pos.sum()
    return np.hypot(fy - gy, fx - gx) * sc, np.hypot(gy - c, gx - c) * sc, cen

