"""Receding-horizon planning over accelerate, cruise, brake, wait and rotate primitives."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from model import (CLEARANCE, DT, GOAL, GRID, HOLD_X, HORIZON, LAYOUTS, NX, NY, RADIUS,
                   START, TICK_SAMPLES, VMAX)


FORWARD, STOP, LEFT, RIGHT = range(4)
HEADINGS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
INF = 1e5
ACTION_COST = np.array([1., 1.025, 1.035, 1.035])
BOX_CORNERS = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


@dataclass
class Layer:
    parent: np.ndarray
    action: np.ndarray
    child: np.ndarray
    points: np.ndarray
    crosses_hold_line: np.ndarray


def trajectory(p, q, velocity_start, velocity_end, t):
    """Distance is quadratic in time on a translation primitive."""
    fractions = np.asarray(t) / DT
    d = velocity_start + velocity_end
    normalized = (2 * velocity_start * fractions + (velocity_end - velocity_start) * fractions**2) / d if d else fractions
    return p + normalized[..., None] * (q - p)


def clearances(lo, hi, blocks):
    lower = np.maximum(blocks[:, 0] - hi[..., 0, None], lo[..., 0, None] - blocks[:, 1])
    upper = np.maximum(blocks[:, 2] - hi[..., 1, None], lo[..., 1, None] - blocks[:, 3])
    return np.hypot(np.maximum(lower, 0.), np.maximum(upper, 0.)).min(axis=-1) - RADIUS


def primary_forecasts(view, restart=True):
    return [m for m in (view.likely, view.stopping, view.resume if restart else None) if m is not None]


def enclosure(view, scale, restart=True, *, axes=None):
    """Cover positions between the motion forecasts in a common heading frame."""
    candidates = primary_forecasts(view, restart)
    axes = view.likely.axes if axes is None else axes
    projections, extents = [], []
    for item in candidates:
        projections.append(item.center @ axes.T)
        rotated = np.abs(axes @ item.axes.T)
        extents.append(item.half_lengths(scale, CLEARANCE + .035) @ rotated.T)
    low = np.min(np.array(projections) - np.array(extents), axis=0)
    high = np.max(np.array(projections) + np.array(extents), axis=0)
    # Disc radii were included in the pedestrian forecast. The tractor keeps a disc-vs-box check.
    return ((low + high) / 2.) @ axes, axes, (high - low) / 2., view.likely.kind == "tractor"


def fits_tractor_ellipse(delta, axes, halves, ellipse_map):
    """Check a unit disc against the tractor box transformed to ellipse coordinates."""
    outside = (np.abs(delta @ axes.T) >= halves).any(axis=-1)
    vertices = (halves[:, None, :] * BOX_CORNERS) @ axes @ ellipse_map
    scaled = delta @ ellipse_map
    for i in range(len(BOX_CORNERS)):
        first = vertices[:, i]
        edge = vertices[:, (i + 1) % len(BOX_CORNERS)] - first
        offset = scaled - first
        fraction = np.clip((offset * edge).sum(axis=-1) / (edge**2).sum(axis=-1), 0., 1.)
        residual = offset - fraction[..., None] * edge
        outside &= (residual**2).sum(axis=-1) >= 1.
    return outside.all(axis=1)


def fits(points, center, axes, halves, shape, ellipse_map=None):
    delta = points - center
    if shape == "tractor_ellipse":
        return fits_tractor_ellipse(delta, axes, halves, ellipse_map)
    along = delta[..., 0] * axes[0, 0] + delta[..., 1] * axes[0, 1]
    across = delta[..., 0] * axes[1, 0] + delta[..., 1] * axes[1, 1]
    if shape == "tractor":
        dx = np.maximum(0., np.abs(along) - halves[:, 0])
        dy = np.maximum(0., np.abs(across) - halves[:, 1])
        return (dx**2 + dy**2 >= RADIUS**2).all(axis=1)
    if shape == "box":
        return ((np.abs(along) >= halves[:, 0]) | (np.abs(across) >= halves[:, 1])).all(axis=1)
    return ((along / halves[:, 0])**2 + (across / halves[:, 1])**2 >= 1.).all(axis=1)


class Lattice:
    def __init__(self, layout, line=False):
        self.line = line
        self.blocks = np.array(LAYOUTS[layout])
        self.q = np.indices((NX, NY, 4, 2), dtype=np.int16).reshape(4, -1).T
        self.xy = self.q[:, :2] * GRID
        self.speed = self.q[:, 3] * VMAX
        self.initial = self.index((*START, 0, 0))
        self.goals = [self.index((*GOAL, h, 0)) for h in range(4)]
        self.finals = set(self.goals)
        self.destinations = self._edges()
        self.distance = self._distances()
        self.layers = {}

    @staticmethod
    def index(state):
        x, y, h, v = state
        return ((x * NY + y) * 4 + h) * 2 + v

    def _edges(self):
        src = self.q
        loc = src[:, :2, None]
        h, moving = src[:, 2], src[:, 3]
        dirs = HEADINGS[h]
        lengths = np.stack((1 + moving, moving, np.zeros(len(src)), np.zeros(len(src))), axis=1)
        target = loc.transpose(0, 2, 1) + lengths[..., None] * dirs[:, None, :]
        head = (h[:, None] + np.array([0, 0, 1, -1])) % 4
        velocity = np.broadcast_to(np.array([1, 0, 0, 0]), head.shape)
        end = self.index((target[..., 0], target[..., 1], head, velocity)).astype(int)
        # All translations are horizontal or vertical, so the endpoint box is the exact swept segment.
        lower = np.minimum(self.xy[:, None, :], target * GRID)
        upper = np.maximum(self.xy[:, None, :], target * GRID)
        valid = ((lower > RADIUS).all(axis=-1)
                 & (upper < np.array([(NX - 1) * GRID, (NY - 1) * GRID]) - RADIUS).all(axis=-1))
        valid &= clearances(lower, upper, self.blocks) > .03
        valid[:, LEFT:] &= moving[:, None] == 0
        if self.line:
            valid &= (src[:, 1, None] == START[1]) & (target[..., 1] == START[1])
        return np.where(valid, end, -1)

    def _distances(self):
        reverse = [[] for _ in self.q]
        for src, row in enumerate(self.destinations):
            for dst in row:
                if dst >= 0 and src != dst:
                    reverse[dst].append(src)
        dist = np.full(len(self.q), INF)
        queue = deque(self.goals)
        dist[self.goals] = 0.
        while queue:
            node = queue.popleft()
            for parent in reverse[node]:
                if dist[parent] == INF:
                    dist[parent] = dist[node] + 1.
                    queue.append(parent)
        return dist

    def local_graph(self, start):
        if start in self.layers:
            return self.layers[start]
        layers, nodes = [], np.array([start])
        for depth in range(HORIZON + 1):
            dest = self.destinations[nodes].copy()
            valid = (dest >= 0) & (self.distance[dest] < INF)
            if depth == HORIZON:
                valid[:, FORWARD] = False
                valid[:, LEFT:] = False
            parent, action = np.nonzero(valid)
            old, new = nodes[parent], dest[parent, action]
            nxt, child = np.unique(new, return_inverse=True)
            a, b = self.speed[old], self.speed[new]
            a, b = a[:, None], b[:, None]
            f = TICK_SAMPLES
            norm = np.divide(2 * a * f + (b - a) * f**2, a + b,
                             out=np.zeros((len(a), len(f))), where=a + b > 0)
            p, q = self.xy[old], self.xy[new]
            points = p[:, None, :] + norm[..., None] * (q - p)[:, None, :]
            crossing = (p[:, 0] <= HOLD_X + 1e-8) & (q[:, 0] > HOLD_X + 1e-8)
            layers.append((len(nodes), np.isin(nodes, self.goals), Layer(parent, action, child, points, crossing)))
            nodes = nxt
        result = layers, nodes
        self.layers[start] = result
        return result

    def plan(self, node, view, hypotheses, envelope, scale, must_hold, request,
             restart=True, approach=False, *, main_footprint=None):
        layers, end = self.local_graph(node)
        future = self.distance[end].copy()
        use_envelope = (main_footprint is None and hypotheses and envelope
                        and (view.stopping is not None or (restart and view.resume is not None)))
        observations = [view.secondary]
        if main_footprint is None and not use_envelope:
            observations.append(view.likely)
            if hypotheses and not envelope and view.stopping is not None:
                observations.append(view.stopping)
            if hypotheses and not envelope and restart and view.resume is not None:
                observations.append(view.resume)
        footprints = [(item.center, item.axes, item.half_lengths(scale, CLEARANCE + .035), item.kind)
                      for item in observations]
        if use_envelope:
            center, axes, half, tractor = enclosure(view, scale, restart)
            footprints.append((center, axes, half, "tractor" if tractor else "box"))
        if main_footprint is not None:
            footprints.append(main_footprint)
        for k in range(HORIZON, -1, -1):
            n, goals, layer = layers[k]
            valid = np.ones(len(layer.parent), dtype=bool)
            if must_hold:
                valid &= ~layer.crosses_hold_line
            for center, axes, halves, kind, *ellipse_map in footprints:
                ids = np.flatnonzero(valid)
                if len(ids) == 0:
                    break
                valid[ids] &= fits(layer.points[ids], center[k], axes, halves[k], kind,
                                   *(matrix[k] for matrix in ellipse_map))
            cost = np.where(valid, future[layer.child] + ACTION_COST[layer.action], INF)
            if k == 0:
                # Before release, the next state must admit one full brake
                # without crossing the hold line. This uses only static geometry.
                if approach:
                    target = self.destinations[node, layer.action]
                    brake = self.destinations[target, STOP]
                    viable = ((brake >= 0) & (self.xy[target, 0] <= HOLD_X + 1e-8)
                              & (self.xy[brake, 0] <= HOLD_X + 1e-8))
                    cost[~viable] = INF
                policy = np.full(4, INF)
                policy[layer.action] = cost
                if policy.min() >= INF:
                    return STOP, True, False
                requested = policy.copy()
                if request == 1 and self.speed[node] > 0.:
                    requested[FORWARD] = INF
                if request == 2:
                    requested[[FORWARD, LEFT, RIGHT]] = INF
                if requested.min() < INF:
                    return int(requested.argmin()), False, False
                return int(policy.argmin()), False, True
            future = np.full(n, INF)
            np.minimum.at(future, layer.parent, cost)
            future[goals] = 0.
        raise AssertionError("Receding-horizon search did not return an action")
