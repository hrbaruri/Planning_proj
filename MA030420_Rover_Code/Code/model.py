"""Maps, paired crossings, and causal prediction for the inspection-robot study."""

from dataclasses import dataclass

import numpy as np


DT = 1.0
GRID = .45
VMAX = 2 * GRID / DT
NX, NY = 35, 23
START, GOAL = (3, 11), (31, 11)
LIMIT = 44
HORIZON = 7
RADIUS = .24
PED_RADIUS = .28
TRACTOR = np.array([1.80, .90])
CLEARANCE = .40
HOLD_X = 6.30
BAND = np.array([[6.50, 4.12], [8.64, 5.78]])
TIMES = np.arange(LIMIT + HORIZON + 2) * DT
TICK_SAMPLES = np.linspace(0., 1., 9)
FORECAST_TIMES = (np.arange(HORIZON + 1)[:, None] + TICK_SAMPLES) * DT
KINDS = ("pedestrian", "tractor")
LAYOUTS = {
    "open_center": ((3.05, 5.15, 6.30, 7.83), (3.85, 5.48, 1.35, 2.45), (9.70, 11.02, 2.25, 3.60)),
    "blocked_center": ((3.73, 5.20, 4.20, 5.72), (9.62, 10.86, 1.18, 2.61), (10.02, 11.10, 6.65, 8.08)),
}


@dataclass
class Episode:
    layout: str
    kind: str
    level: str
    seed: int
    motion: str
    first_hidden: int
    first_visible: int
    times: np.ndarray
    positions: np.ndarray
    angles: np.ndarray
    reports: np.ndarray
    noise_std: np.ndarray

    def trace_clock(self, t):
        xy = np.stack([
            np.interp(t, self.times, c) for c in self.positions.reshape(len(self.times), 4).T
        ], axis=-1).reshape((*np.shape(t), 2, 2))
        angles = np.stack([np.interp(t, self.times, a) for a in self.angles.T], axis=-1)
        return xy, angles


def ease(value):
    x = np.clip(value, 0., 1.)
    return x * x * (3. - 2. * x)


def episode(layout, kind, level, seed, motion, *, outage_steps=None):
    """Keep initial state, outage, background actor and noise identical within a pair."""
    rng = np.random.default_rng(np.random.SeedSequence([
        seed, list(LAYOUTS).index(layout), KINDS.index(kind), int(level == "stress"), 49383
    ]))
    stress = level == "stress"
    first = int(rng.integers(4, 7))
    delay = int(rng.integers(5, 10) if stress else rng.integers(3, 8))
    # Make the main actor hesitate around the central crossing, with a distribution of stopping points.
    x0 = rng.uniform(7.43, 7.91)
    y_stop = rng.uniform(4.20, 5.58) if not stress else rng.uniform(3.84, 5.90)
    speed = rng.uniform(.87, 1.27) if kind == "pedestrian" else rng.uniform(.91, 1.38)
    braking_time = rng.uniform(.7, 1.25) if not stress else rng.uniform(.38, 1.73)
    brake_at = first + rng.uniform(-.26, .22)
    accelerate_at = first + delay + rng.uniform(.6, 2.35)
    start_y = y_stop - speed * brake_at - .5 * speed * braking_time
    t = np.linspace(0., TIMES[-1], int(TIMES[-1] * 40) + 1)
    if motion == "stops":
        active_brake = np.clip(t - brake_at, 0., braking_time)
        y = start_y + speed * np.minimum(t, brake_at) + speed * (
            active_brake - .5 * active_brake**2 / braking_time
        )
        active_restart = np.maximum(0., t - accelerate_at)
        moving_restart = np.minimum(active_restart, braking_time)
        y += speed * (.5 * moving_restart**2 / braking_time + np.maximum(active_restart - braking_time, 0.))
    else:
        y = start_y + speed * t
    latent_turn = rng.choice((-1., 1.)) * rng.uniform(.26, .58)
    if stress:
        travel = rng.uniform(1.65, 3.05)
        x = x0 + latent_turn * ease((y - (start_y + speed * brake_at)) / travel)
    else:
        x = np.full_like(t, x0)
    direction = np.gradient(np.column_stack((x, y)), axis=0)
    # A tractor keeps the last meaningful body angle when it is stopped.
    angle = np.full_like(t, np.pi / 2)
    for k in range(1, len(t)):
        angle[k] = (np.arctan2(direction[k, 1], direction[k, 0])
                    if np.linalg.norm(direction[k]) > .002 else angle[k - 1])
    angle = np.unwrap(angle)

    aux_up = bool(rng.integers(2))
    aux_speed = rng.uniform(.32, .62)
    aux_x = rng.uniform(12.00, 12.75)
    aux_y = (rng.uniform(-1.3, .8) + aux_speed * t if aux_up else
             rng.uniform(9.25, 11.0) - aux_speed * t)
    xy = np.stack((np.column_stack((x, y)), np.column_stack((np.full_like(y, aux_x), aux_y))), axis=1)
    angles = np.column_stack((angle, np.full_like(t, np.pi / 2 if aux_up else -np.pi / 2)))
    noise = np.array([[.18, .24], [.13, .18]]) if stress else np.array([[.09, .12], [.08, .10]])
    actual_noise = noise * (1.32 if stress else 1.)
    measured = xy[::40].copy()
    measured += rng.normal(size=measured.shape) * actual_noise
    # Vary only the sensor mask in a replay. The restart time above still
    # follows the original draw, keeping the physical trajectory identical.
    if outage_steps is not None:
        if not isinstance(outage_steps, int) or not 1 <= outage_steps < LIMIT - first:
            raise ValueError("The mask must end within the trial")
        delay = outage_steps
    measured[first:first + delay, 0] = np.nan
    return Episode(layout, kind, level, seed, motion, first, first + delay, t, xy, angles, measured, noise)


def filter_positions(reports, sigma):
    """Independent two-axis constant-velocity Kalman updates."""
    transition = np.array([[1., DT], [0., 1.]])
    uncertainty = np.outer([.5 * DT ** 2, DT], [.5 * DT ** 2, DT])
    q = np.array([.12**2, .24**2])[:, None, None] * uncertainty
    r = np.square(sigma)
    state = np.column_stack((reports[0], np.zeros(2)))
    cov = np.stack([np.diag([v, .58]) for v in r])
    states, covariances = [state.copy()], [cov.copy()]
    for point in reports[1:]:
        state = state @ transition.T
        cov = transition @ cov @ transition.T + q
        if np.all(np.isfinite(point)):
            gain = cov[:, :, 0] / (cov[:, :1, 0] + r[:, None])
            state += gain * (point - state[:, 0])[:, None]
            ident = np.broadcast_to(np.eye(2), (2, 2, 2)).copy()
            ident[:, :, 0] -= gain
            cov = ident @ cov @ ident.transpose(0, 2, 1) + r[:, None, None] * gain[:, :, None] * gain[:, None, :]
        states.append(state.copy())
        covariances.append(cov.copy())
    return np.array(states), np.array(covariances)


@dataclass
class Footprint:
    center: np.ndarray
    axes: np.ndarray
    uncertainty: np.ndarray
    kind: str

    def half_lengths(self, scale, gap):
        dims = TRACTOR if self.kind == "tractor" else np.full(2, PED_RADIUS + RADIUS)
        return dims + gap + scale * self.uncertainty


def forecast(state, cov, elapsed, kind, brake=False, forward=None):
    v = state[:, 1].copy()
    v[0] = np.clip(v[0], -.38, .38)
    v[1] = np.clip(v[1], -1.65, 1.65) if forward is None else np.clip(v[1], -.20, 1.65)
    t = elapsed
    if brake:
        coast, braking_time = .55, 1.05
        dt = np.clip(elapsed - coast, 0., braking_time)
        t = np.minimum(elapsed, coast) + dt - .5 * dt**2 / braking_time
    center = state[:, 0] + t[..., None] * v
    direction = v / np.linalg.norm(v) if np.linalg.norm(v) > .27 else np.array([0., 1.])
    axes = np.stack([direction, [-direction[1], direction[0]]])
    # Cap the long-horizon inflation to keep the operating region finite. The cap is a model choice.
    variance = (cov[:, 0, 0] + 2. * t[..., None] * cov[:, 0, 1] + t[..., None]**2 * cov[:, 1, 1])
    model_error = (.09 + np.array([.085, .14]) * elapsed[..., None]) ** 2
    std = np.sqrt((np.maximum(0., variance) + model_error) @ (axes**2).T)
    return Footprint(center, axes, np.minimum(std, [.96, .72]), kind)


@dataclass
class Perception:
    seen: bool
    confirmed: bool
    time_missing: int
    likely: Footprint
    stopping: Footprint | None
    secondary: Footprint
    resume: Footprint | None


def perception(ep):
    main, cov = filter_positions(ep.reports[:, 0], ep.noise_std[0])
    secondary, other_cov = filter_positions(ep.reports[:, 1], ep.noise_std[1])
    output = []
    observed_twice, last_stable, last_seen, last_missed = 2, 0, 0, -100
    for tick in range(LIMIT):
        seen = bool(np.isfinite(ep.reports[tick, 0]).all())
        if seen:
            observed_twice += 1
            last_seen = tick
        else:
            observed_twice = 0
            last_missed = tick
        confirmed = observed_twice >= 2
        if confirmed:
            last_stable = tick
        likely = forecast(main[tick], cov[tick], FORECAST_TIMES, ep.kind, forward=True)
        other = forecast(secondary[tick], other_cov[tick], FORECAST_TIMES, "pedestrian")
        stop = None
        if not confirmed:
            dt = FORECAST_TIMES + (tick - last_stable) * DT
            stop = forecast(main[last_stable], cov[last_stable], dt, ep.kind, brake=True, forward=True)
        resume = None
        if seen and tick - last_missed <= 5 and 2.2 < main[tick, 1, 0] < 8.3:
            forward = float(np.clip(main[tick, 1, 1], 0., 1.38))
            duration = np.minimum(FORECAST_TIMES, max(0., (1.38 - forward) / .95))
            dy = .475 * duration**2 + .95 * duration * (FORECAST_TIMES - duration)
            centers = likely.center.copy()
            centers[..., 1] += dy
            resume = Footprint(centers, likely.axes, likely.uncertainty, ep.kind)
        output.append(Perception(seen, confirmed, tick - last_seen, likely, stop, other, resume))
    return output


def gap_to_actor(robot, actor, theta, kind):
    delta = robot - actor
    if kind == "pedestrian":
        return np.linalg.norm(delta, axis=-1) - PED_RADIUS - RADIUS
    c, s = np.cos(theta), np.sin(theta)
    local = np.stack([delta[..., 0] * c + delta[..., 1] * s,
                      -delta[..., 0] * s + delta[..., 1] * c], axis=-1)
    extent = np.abs(local) - TRACTOR
    return (np.linalg.norm(np.maximum(extent, 0.), axis=-1)
            + np.minimum(np.max(extent, axis=-1), 0.)) - RADIUS
