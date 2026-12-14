"""Common crossing dynamics, tracking, trajectory candidates, and MDP solver."""

from collections import Counter, defaultdict
from itertools import product
from statistics import mean

import numpy as np


DT = .25
N = 112
TIMES = np.arange(N + 1) * DT
START, GOAL = -6.75, 5.40
VMAX, BRAKE = 1.35, 1.40
RADIUS = .27
FOOTPRINT = {"pedestrian": (.30, .30), "tractor": (1.80, .90)}
ACTORS = tuple(FOOTPRINT)
SCENES = ("steady", "hesitate", "turn")
MODES = ("continue", "slow", "yield")
CAPS = (VMAX, .65, 0.)
PLAN = 14
TAIL = 5
PREDICT = np.arange(PLAN + TAIL + 1) * DT
MOVES = tuple(product((-BRAKE, -.55, 0., .72), repeat=3))
SEQUENCES = np.asarray([
    [first] * 3 + [second] * 4 + [third] * (PLAN - 7) + [-BRAKE] * TAIL
    for first, second, third in MOVES
]).T


def case_input(actor, kind, occluded, noisy, seed):
    rng = np.random.default_rng(np.random.SeedSequence([51057, seed, SCENES.index(kind), ACTORS.index(actor)]))
    speed = rng.uniform(.93, 1.62) if actor == "pedestrian" else rng.uniform(.98, 1.75)
    start_y = rng.uniform(-8.40, -5.70)
    speeds = np.full(len(TIMES), speed)
    peak = (-start_y - 1.2) / speed + rng.uniform(-.7, .35)
    if kind == "hesitate":
        speeds *= 1 - rng.uniform(.65, .98) * np.exp(-.5 * ((TIMES - peak) / rng.uniform(.65, 1.25)) ** 2)
    ys = start_y + np.r_[0., DT * np.cumsum(speeds[:-1])]
    xs = np.full(len(TIMES), rng.uniform(-.47, .47))
    if kind == "turn":
        amplitude = rng.uniform(.60, 1.50) if actor == "pedestrian" else rng.uniform(.48, 1.12)
        xs += amplitude * rng.choice((-1, 1)) * np.tanh((ys + .7) / 2.4)
    center = np.column_stack((xs, ys))
    diffs = np.gradient(center, axis=0)
    heading = np.arctan2(diffs[:, 1], diffs[:, 0])
    noise = (.18, .24) if noisy else (.075, .095)
    measured = center + rng.normal(size=center.shape) * np.asarray(noise)
    missing = np.zeros(len(TIMES), dtype=bool)
    if occluded:
        onset = max(1.0, peak + rng.uniform(-1.3, .40))
        missing = (TIMES >= onset) & (TIMES < onset + rng.uniform(1.35, 2.75))
    return {
        "actor": actor, "scene": kind, "occluded": occluded, "noisy": noisy, "seed": seed,
        "true_center": center, "heading": heading, "measurements": measured,
        "missing": missing, "noise": noise,
    }


def filter_motion(case):
    """Estimate position and velocity causally, growing covariance on missed detections."""
    h = np.column_stack((np.eye(2), np.zeros((2, 2))))
    f = np.eye(4)
    f[:2, 2:] = DT * np.eye(2)
    gain = np.vstack((.5 * DT ** 2 * np.eye(2), DT * np.eye(2)))
    q = gain @ np.diag((.48 ** 2, .75 ** 2)) @ gain.T
    r = np.diag(np.square(case["noise"]))
    state = np.r_[case["measurements"][0], 0., 1.25]
    cov = np.diag((*np.square(case["noise"]), .28, .40))
    projections = np.column_stack((PREDICT, PREDICT ** 2))
    predictions = []
    for k, point in enumerate(case["measurements"]):
        if k:
            state = f @ state
            cov = f @ cov @ f.T + q
        if not case["missing"][k]:
            multiplier = np.linalg.solve(h @ cov @ h.T + r, h @ cov).T
            state += multiplier @ (point - h @ state)
            left = np.eye(4) - multiplier @ h
            cov = left @ cov @ left.T + multiplier @ r @ multiplier.T
        vx, vy = np.clip(state[2:], (-.95, .04), (.95, 2.2))
        phi = float(np.arctan2(vy, vx)) if np.hypot(vx, vy) > .25 else np.pi / 2
        phi = float(np.clip(phi, .95, 2.19))
        projected = state[:2] + PREDICT[:, None] * (vx, vy)
        change = cov[:2, 2:] + cov[2:, :2]
        variances = (cov[:2, :2] + projections[:, 0, None, None] * change
                     + projections[:, 1, None, None] * cov[2:, 2:]
                     + (DT * PREDICT ** 3 / 3)[:, None, None] * np.diag((.48 ** 2, .75 ** 2)))
        cos, sin = np.cos(phi), np.sin(phi)
        axes = np.array(((cos, sin), (-sin, cos)))
        sigma = np.sqrt(np.maximum(0., np.einsum("ni,tij,nj->tn", axes, variances, axes)))
        predictions.append((projected, axes, sigma, float(state[1]), float(cov[1, 1])))
    return predictions


def signed_gap(x, center, axes, half_lengths):
    offset_x, offset_y = x - center[..., 0], -center[..., 1]
    across = np.abs(offset_x * axes[..., 1, 0] + offset_y * axes[..., 1, 1]) - half_lengths[..., 1]
    along = np.abs(offset_x * axes[..., 0, 0] + offset_y * axes[..., 0, 1]) - half_lengths[..., 0]
    border = np.hypot(np.maximum(across, 0), np.maximum(along, 0)) + np.minimum(np.maximum(across, along), 0)
    return border - RADIUS


def candidate_paths(x, speed, cap):
    positions = np.empty((len(PREDICT), SEQUENCES.shape[1]))
    velocities = np.empty_like(positions)
    positions[0], velocities[0] = x, speed
    for k, acceleration in enumerate(SEQUENCES, 1):
        previous = velocities[k - 1]
        next_ = np.clip(previous + acceleration * DT, 0., VMAX)
        next_ = np.minimum(next_, np.maximum(cap, previous - BRAKE * DT))
        velocities[k] = next_
        positions[k] = positions[k - 1] + .5 * DT * (previous + next_)
    return positions, velocities


def plan(x, speed, track, scheme, pad, footprint, cap=VMAX):
    center, axes, sigma, _, _ = track
    positions, velocities = candidate_paths(x, speed, cap)
    paddings = .12 + pad * sigma if scheme == "adaptive" else np.zeros_like(sigma) + pad
    padded = footprint + paddings
    margins = signed_gap(positions, center[:, None, :], axes, padded[:, None, :])
    middle = signed_gap(.5 * (positions[1:] + positions[:-1]),
                        (.5 * (center[1:] + center[:-1]))[:, None, :], axes,
                        (.5 * (padded[1:] + padded[:-1]))[:, None, :])
    valid = (margins[1:] >= .015).all(axis=0) & (middle >= .015).all(axis=0)
    effort = np.sum(np.diff(velocities[:PLAN + 1], axis=0) ** 2, axis=0)
    score = np.abs(GOAL - np.minimum(positions[PLAN], GOAL)) + .22 * effort
    if not valid.any():
        braking = max(0., speed - BRAKE * DT)
        return x + .5 * DT * (speed + braking), braking, True
    index = int(np.argmin(np.where(valid, score, np.inf)))
    return float(positions[1, index]), float(velocities[1, index]), False


def rear_edge(track, actor):
    _, axes, _, center_y, y_var = track
    half_length, half_width = FOOTPRINT[actor]
    extent = half_length if actor == "pedestrian" else abs(axes[0, 1]) * half_length + abs(axes[1, 1]) * half_width
    return center_y - extent, y_var


def stop_line(x, speed, track, actor):
    rear, y_var = rear_edge(track, actor)
    clear = rear >= .38 + .9 * np.sqrt(y_var)
    target = VMAX if clear else min(VMAX, np.sqrt(2 * .7 * max(0., -2.35 - x)))
    next_ = float(np.clip(target, max(0., speed - BRAKE * DT), min(VMAX, speed + .72 * DT)))
    return x + .5 * DT * (speed + next_), next_, False




def fit(transitions, support):
    """Estimate a small MDP from observed transitions and run Bellman value iteration."""
    states = defaultdict(lambda: defaultdict(list))
    for source, action, reward, target in transitions:
        states[source][action].append((reward, target))
    model = {}
    for state, actions in states.items():
        valid = {}
        for action, samples in actions.items():
            n = len(samples)
            if n >= support:
                valid[action] = (mean(reward for reward, _ in samples),
                                 {target: count / n for target, count in Counter(target for _, target in samples).items()},
                                 n)
        if valid:
            model[state] = valid

    values = dict.fromkeys(model, 0.)
    policy = {}
    for _ in range(110):
        improved = {}
        for state, actions in model.items():
            scores = {a: reward + .95 * sum(rate * (values.get(target, -2.) if target is not None else 0.)
                                             for target, rate in distribution.items())
                      for a, (reward, distribution, _) in actions.items()}
            choice = max(scores, key=lambda a: (scores[a], -a))
            improved[state] = scores[choice]
            policy[state] = choice
        if max((abs(values[state] - value) for state, value in improved.items()), default=0.) < 1e-5:
            break
        values = improved
    return policy, model
