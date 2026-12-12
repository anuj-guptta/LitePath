"""Muon track topology for a single LAPPD, in the module's own frame.

Used by ``batch-lappd --sample-mode intercept`` and by the ``viz-lappd``
viewer, so both define a track the same way.

Frame: the housing-local frame of the standalone module (housing at the
origin, photocathode normal along +z, photocathode plane parallel to x-y).
The strips run along y (the housing's y axis, see
``engine.kernel._lappd_local_coords``), so y is the along-strip direction
and x the across-strip direction.

Angles (degrees), both measured from the photocathode normal:

* ``alpha`` = atan(dx / |dz|): projected angle in the x-z plane (across strips)
* ``beta``  = atan(dy / |dz|): projected angle in the y-z plane (along strips)

The muon travels toward -z, into the photocathode face, so its direction is
(tan alpha, tan beta, -1), normalised.  A positive angle means the muon moves
toward +x (alpha) or +y (beta).  The total angle off the normal is
``theta_inc`` = acos(|dz|) = atan(sqrt(tan^2 alpha + tan^2 beta)).

An intercept track is fixed by a target point on the photocathode plane
(given relative to the photocathode centre), the two angles, and the
distance from the start point to the target, measured along the track.
"""

from __future__ import annotations

import math

import numpy as np

# Projected angles must stay below this (deg): at 90 the track never reaches
# the photocathode plane.
MAX_ANGLE_DEG = 89.0


def direction_from_angles(alpha_deg: float, beta_deg: float) -> tuple[float, float, float]:
    """Unit direction (dx, dy, dz) for projected angles *alpha*, *beta* (deg)."""
    for name, value in (("alpha", alpha_deg), ("beta", beta_deg)):
        if not abs(value) <= MAX_ANGLE_DEG:
            raise ValueError(f"{name} = {value} deg: must be within "
                             f"±{MAX_ANGLE_DEG:g} deg of the normal")
    tx = math.tan(math.radians(alpha_deg))
    ty = math.tan(math.radians(beta_deg))
    norm = math.sqrt(tx * tx + ty * ty + 1.0)
    return (tx / norm, ty / norm, -1.0 / norm)


def angles_from_direction(direction) -> tuple:
    """``(alpha, beta, theta_inc)`` in degrees for direction(s) heading into -z.

    Accepts one direction ``(dx, dy, dz)`` or an ``(N, 3)`` array; returns
    floats or arrays to match.  Directions with dz >= 0 (not heading into the
    photocathode face) give NaN.
    """
    d = np.asarray(direction, dtype=np.float64)
    single = d.ndim == 1
    d = np.atleast_2d(d)
    norm = np.linalg.norm(d, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = d / norm[:, None]
        forward = d[:, 2] < 0.0
        az = np.where(forward, -d[:, 2], np.nan)
        alpha = np.degrees(np.arctan(d[:, 0] / az))
        beta = np.degrees(np.arctan(d[:, 1] / az))
        theta = np.degrees(np.arccos(np.clip(az, 0.0, 1.0)))
    if single:
        return float(alpha[0]), float(beta[0]), float(theta[0])
    return alpha, beta, theta


def intercept_track(
    target_xy: tuple[float, float],
    alpha_deg: float,
    beta_deg: float,
    back_distance_mm: float,
    pc_centre,
) -> dict:
    """Start point and direction of a track through a photocathode point.

    Parameters
    ----------
    target_xy : (x, y) in mm, relative to the photocathode centre.
    alpha_deg, beta_deg : projected angles (see module docstring).
    back_distance_mm : distance from the start point to the target, along
        the track (> 0).
    pc_centre : photocathode centre (x, y, z) in the housing frame.

    Returns
    -------
    dict with ``start`` (x, y, z), ``dir`` (unit), ``intercept`` (absolute
    x, y, z of the target on the photocathode plane) and ``theta_inc`` (deg).
    """
    if not back_distance_mm > 0.0:
        raise ValueError(f"back distance must be > 0 mm, got {back_distance_mm}")
    d = direction_from_angles(alpha_deg, beta_deg)
    intercept = (float(pc_centre[0]) + float(target_xy[0]),
                 float(pc_centre[1]) + float(target_xy[1]),
                 float(pc_centre[2]))
    start = tuple(intercept[i] - back_distance_mm * d[i] for i in range(3))
    return {
        "start": start,
        "dir": d,
        "intercept": intercept,
        "theta_inc": math.degrees(math.acos(-d[2])),
    }


def point_in_box(point, centre, half, margin: float = 0.0) -> bool:
    """True if *point* lies inside the axis-aligned box (grown by *margin*)."""
    return all(abs(float(point[i]) - float(centre[i])) < float(half[i]) + margin
               for i in range(3))
