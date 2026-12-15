"""Center prediction regions and their use by the existing lattice planner."""

from dataclasses import dataclass

import numpy as np

from model import CLEARANCE, HORIZON, PED_RADIUS, RADIUS
from planner import enclosure, primary_forecasts
from study import Mode


BASELINES = {
    "baseline_cv": Mode(.49),
    "baseline_enclosure": Mode(.49, coverage=True, envelope=True, restart=True),
}
SINGLE, ENCLOSURE = "cp_single", "cp_enclosure"
CP_METHODS = (SINGLE, ENCLOSURE)
COVERAGES = (60, 80, 90, 95)
MAX_MISSING = 9
PADDING = CLEARANCE + .035
AXES = np.array([[0., 1.], [1., 0.]])  # Fixed scene axes: (along Y, across X).
SCALES = np.array([8., 1.])
ATOL = 1e-10


def missing_group(time_missing):
    if not 0 <= time_missing <= MAX_MISSING:
        raise ValueError(f"Unsupported time_missing={time_missing}; calibrated range is 0..{MAX_MISSING}")
    return time_missing


def center_bounds(items, axes, scale=0.):
    centers = np.stack([item.center @ axes.T for item in items])
    if not scale:
        return centers.min(axis=0), centers.max(axis=0)
    extents = np.stack([(scale * item.uncertainty) @ np.abs(axes @ item.axes.T).T for item in items])
    return (centers - extents).min(axis=0), (centers + extents).max(axis=0)


def rectangle_score(low, high, point, scales=1.):
    error = np.maximum(low - point, point - high) / scales
    return np.maximum(0., error.max(axis=-1))


@dataclass(frozen=True)
class CenterScores:
    interval: np.ndarray
    n_hypotheses: int
    widths: np.ndarray | None = None

    @property
    def shape(self):
        return "ellipse" if self.widths is None else "box"

    def dimensions_and_area(self, q):
        widths = 2 * q[:, None] * SCALES
        if self.widths is None:
            return widths, (np.pi / 4) * widths.prod(axis=-1)
        widths = self.widths + widths[:, None, :]
        return widths.mean(axis=-2), widths.prod(axis=-1).mean(axis=-1)


def cp_scores(view, truth):
    error = (truth - view.likely.center) @ AXES.T
    single = CenterScores(np.linalg.norm(error / SCALES, axis=-1).max(axis=-1), 1)
    items = primary_forecasts(view)
    if len(items) == 1:
        return {SINGLE: single, ENCLOSURE: single}
    low, high = center_bounds(items, AXES)
    score = rectangle_score(low, high, truth @ AXES.T, SCALES).max(axis=-1)
    multi = CenterScores(score, len(items), high - low)
    return {SINGLE: single, ENCLOSURE: multi}


def baseline_region(view, truth, method):
    main = view.likely
    design = BASELINES[method]
    items = primary_forecasts(view, design.restart) if design.envelope else [main]
    scale = design.margin
    if len(items) > 1:
        low, high = center_bounds(items, main.axes, scale)
        inside = rectangle_score(low, high, truth @ main.axes.T) <= ATOL
        widths = high - low
        area, shape = widths.prod(axis=-1), "box"
    else:
        delta = np.abs((truth - main.center) @ main.axes.T)
        halves = scale * main.uncertainty
        widths = 2 * halves
        if main.kind == "tractor":
            inside = (delta <= halves + ATOL).all(axis=-1)
            area, shape = 4 * halves.prod(axis=-1), "box"
        else:
            nonzero = halves > 0.
            normalized = np.divide(delta, halves, out=np.zeros_like(delta), where=nonzero)
            inside = ((normalized**2).sum(axis=-1) <= 1 + ATOL) & ((delta <= ATOL) | nonzero).all(axis=-1)
            area, shape = np.pi * halves.prod(axis=-1), "ellipse"
    # Log the projection widths along the fixed scene axes for every method.
    rotated = AXES @ main.axes.T
    widths = np.sqrt(widths**2 @ (rotated**2).T) if shape == "ellipse" else widths @ np.abs(rotated).T
    return inside.all(axis=-1), area.mean(axis=-1), len(items), shape, widths.mean(axis=-2)


def quantile(sorted_scores, coverage_percent):
    """Return the one-based split conformal rank and finite quantile, if available."""
    n = len(sorted_scores)
    k = ((n + 1) * coverage_percent + 99) // 100
    return k, float(sorted_scores[k - 1]) if k <= n else None


def outer_ellipse(q, radius):
    """Outer ellipse for adding a disc to the center ellipse.

    For q > 0, bound squared support with (x + y)^2 <= (1 + t)x^2 + (1 + 1/t)y^2,
    using t = radius / (q * geometric_mean(scales)). The factored axes below
    also give the exact disc at q = 0.
    """
    geometric_mean = np.sqrt(SCALES.prod())
    q = q[:, None]
    return np.sqrt((q + radius / geometric_mean) * (q * SCALES**2 + radius * geometric_mean))


def planning_region(view, method, q):
    """Use the same center geometry as calibration plus physical clearance."""
    assert q.shape == (HORIZON + 1,) and (np.isfinite(q) & (q >= 0.)).all()
    if method == ENCLOSURE and len(primary_forecasts(view)) > 1:
        center, axes, half, tractor = enclosure(view, scale=0., restart=True, axes=AXES)
        return center, axes, half + q[:, None, None] * SCALES, "tractor" if tractor else "box"
    item = view.likely
    if item.kind == "tractor":
        # Check the original oriented box in coordinates where the enlarged
        # center ellipse (including the robot disc) has unit radius.
        ellipse_map = AXES.T / outer_ellipse(q, RADIUS)[:, None, :]
        return item.center, item.axes, item.half_lengths(0., PADDING), "tractor_ellipse", ellipse_map
    halves = outer_ellipse(q, PED_RADIUS + RADIUS + PADDING)
    return item.center, AXES, np.broadcast_to(halves[:, None, :], item.center.shape), "ellipse"
