"""The paper's calibration metric, self-contained.

Vendored verbatim from the implementation that produced the published
calibration numbers, so this repository can reproduce them without the
research tree it was developed in. Do not "improve" these functions: their
value is that they are the same code that produced the published cells.

The metric, in one sentence: unproject a grid of image pixels with the
ESTIMATED model, project the rays back through the GT camera, and measure the
pixel displacement.

  calib_err_pixels        e_cal -- includes the focal.
  calib_err_pixels_shape  e_dist -- the same after the single best focal
                          gauge, found by minimising the median over a scale
                          on the ray's z. The gauge acts on rays, so it is
                          exact and identical for every method.

grid_pixels keeps the inner 95% of the radius at which the GT camera still
round-trips, which is the edge of the fisheye circle. A rectangular margin
instead keeps image CORNERS, which lie outside the lens on every fisheye here
and where the GT model itself errs by ~120px.
"""
import numpy as np



def valid_radius(gt_cam, probe=400):
    """Largest radius (px from image centre) at which the GT camera still
    round-trips pixel -> ray -> pixel. That is the edge of the FISHEYE CIRCLE.

    MEASURED 2026-08-09: beyond it the GT model itself returns a point ~120px
    from where it started, so any "error" there is the ground truth failing, not
    the estimate. The invalid fraction is large and very dataset-dependent --
    kitti360 32.8% of the frame, fiord 24.7%, tumvi 7.0%, scannetpp 0% -- so a
    fixed RECTANGULAR margin cannot express it: a 5% margin reaches r~1.27 of the
    half-diagonal and a 10% margin r~1.13, while the circle ends at r=0.64-0.82.
    """
    import numpy as _np
    cx, cy = gt_cam.width / 2.0, gt_cam.height / 2.0
    rmax = float(_np.hypot(cx, cy))
    th = _np.linspace(0, 2 * _np.pi, 16, endpoint=False)
    rs = _np.linspace(rmax / probe, rmax, probe)
    good = rmax
    for r in rs:
        p = _np.c_[cx + r * _np.cos(th), cy + r * _np.sin(th)]
        try:
            ray = _np.asarray(gt_cam.cam_from_img(p), float)
            q = _np.asarray(gt_cam.img_from_cam(_np.c_[ray, _np.ones(len(ray))]), float)
        except Exception:
            good = r; break
        ok = _np.isfinite(q).all(1)
        if (not ok.all()) or _np.linalg.norm(q[ok] - p[ok], axis=1).max() > 1.0:
            good = r
            break
    return good

def grid_pixels(w, h, step=40, margin=0.0, gt_cam=None, cut=0.95):
    """Grid over the VALID FISHEYE DISC, keeping the inner `cut` of its radius.

    User spec (2026-08-09): cut 5% off the fisheye, i.e. keep r <= 0.95*R where R
    is the radius at which the GT camera stops round-tripping. Rectangular
    margins were the bug: they keep image CORNERS, which are outside the lens on
    every fisheye here, and there the GT round-trip error is ~120px -- that ring
    alone took tumvi/room1 colmap_fisheye from 0.768 to 4.679 mean.
    gt_cam=None falls back to the old rectangular behaviour (perspective data).
    """
    us = np.arange(int(w * margin), int(w * (1 - margin)) if margin else w, step)
    vs = np.arange(int(h * margin), int(h * (1 - margin)) if margin else h, step)
    uu, vv = np.meshgrid(us, vs)
    pix = np.c_[uu.ravel(), vv.ravel()].astype(float)
    if gt_cam is not None:
        R = valid_radius(gt_cam) * cut
        r = np.hypot(pix[:, 0] - w / 2.0, pix[:, 1] - h / 2.0)
        pix = pix[r <= R]
    return pix

def poly_unproject(pix, cx, cy, scale, focal, poly):
    """Even-power poly-division: pixel -> ray (x, y, z), z = focal + sum c_m r^2^(m+1)."""
    x = (pix[:, 0] - cx) / scale
    y = (pix[:, 1] - cy) / scale
    r2 = x * x + y * y
    z = np.full(len(pix), float(focal))
    for m, c in enumerate(poly):
        z = z + c * (r2 ** (m + 1))
    return np.c_[x, y, z]

def unproj_poly(focal_n, cx, cy, scale, poly):
    return lambda pix: poly_unproject(pix, cx, cy, scale, focal_n, poly)

def calib_err_pixels(gt_cam, unproject_fn, w, h, step=40):
    """Per-grid-pixel calibration error (px): unproject_est -> GT.project."""
    pix = grid_pixels(w, h, step, gt_cam=gt_cam)
    rays = unproject_fn(pix)                       # (M, 3)
    p2 = np.asarray(gt_cam.img_from_cam(rays), float)
    ok = np.isfinite(p2).all(axis=1)
    return np.linalg.norm(p2[ok] - pix[ok], axis=1)

def calib_err_pixels_shape(gt_cam, unproject_fn, w, h, step=40, ret_scale=False):
    """DISTORTION-ONLY calibration error: the same reprojection, but AFTER the
    single best focal gauge. What survives is the shape of the radial map.

    Why (user, 2026-08-07; PRaDA's own protocol): PRaDA's projective stage fixes
    the distortion only UP TO a focal, recovering the focal in a separate step.
    Charging every method for focal AND distortion jointly therefore scores PRaDA
    on a quantity its main stage does not claim, and it lets a good distortion
    model be buried by a focal offset. This is the calibration analogue of the
    gravity shape/gauge split we already report.

    THE GAUGE IS EXACT AND METHOD-AGNOSTIC because it acts on RAYS, not on any
    one parameterization: a ray (x, y, z) and (x, y, s*z) differ by scaling x, y
    by 1/s, which for a pinhole is precisely f -> s*f, and for the poly-division
    model is precisely the `setFocal` rescale (focal and every coefficient by s)
    that gravity_sampson.cc applies when it installs a Hartley median focal. So
    one implementation gives every method -- ours, PRaDA, COLMAP, GLOMAP,
    GeoCalib -- the same gauge freedom, with no per-model special-casing.

    The principal point is deliberately NOT freed: it is part of the calibration
    each method is responsible for, not part of the focal gauge.
    """
    from scipy.optimize import minimize_scalar
    pix = grid_pixels(w, h, step, gt_cam=gt_cam)
    rays = np.asarray(unproject_fn(pix), float)    # (M, 3)

    def err_at(s):
        r = rays.copy()
        r[:, 2] *= s
        p2 = np.asarray(gt_cam.img_from_cam(r), float)
        ok = np.isfinite(p2).all(axis=1)
        return np.linalg.norm(p2[ok] - pix[ok], axis=1)

    def cost(log_s):
        e = err_at(float(np.exp(log_s)))
        return float(np.median(e)) if len(e) else np.inf

    # log-scale bounds keep s > 0; a factor 5 brackets any plausible focal error
    # (GeoCalib's worst observed on this study is ~50%).
    res = minimize_scalar(cost, bounds=(np.log(0.2), np.log(5.0)),
                          method="bounded", options={"xatol": 1e-4})
    s = float(np.exp(res.x))
    # CLAMP to s=1. `bounded` is a Brent variant on a non-convex, non-smooth
    # (median) objective, so it is NOT guaranteed to beat the no-gauge point.
    # Falling back whenever it does not makes "shape <= joint" hold per image by
    # construction instead of by luck. MEASURED 2026-08-07: this never binds on
    # the current data (0 of 218 images across eth3d/euroc/fiord/scannetpp), so
    # it changes no reported number -- it only removes a failure mode.
    e_opt, e_one = err_at(s), err_at(1.0)
    if len(e_one) and (not len(e_opt) or np.median(e_opt) > np.median(e_one)):
        s, e_opt = 1.0, e_one
    return (e_opt, s) if ret_scale else e_opt


# ----------------- estimated-model unproject builders (one per method) --------
