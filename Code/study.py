"""Run a paired evaluation of visibility-aware yielding, including a learned speed layer."""

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from model import (ACTORS, BRAKE, CAPS, DT, FOOTPRINT, GOAL, N, PLAN, PREDICT, RADIUS,
                   SCENES, START, TIMES, VMAX, candidate_paths, case_input, filter_motion,
                   fit, plan, rear_edge, signed_gap, stop_line)


DATA = Path(__file__).resolve().parents[1] / "Data"
GAP = .40
LIMIT = N * DT
BASE_PAD = .12
HOLD_LINE = {"pedestrian": -1.65, "tractor": -3.0}
PRIOR_SCALE = {"pedestrian": 1.20, "tractor": .95}
FIT_SIGMA_V = {False: (.075, .028), True: (.170, .095)}
AUDIT = np.linspace(0., 1., 33)
COST_WEIGHT = .22


@dataclass(frozen=True)
class Setting:
    estimator: str
    scale: float = 0.
    gate: float = 0.
    loss_boost: float = 0.
    observed_release: bool = False


def make_cases(first, count, profile):
    for actor, scene, seed in product(ACTORS, SCENES, range(first, first + count)):
        if profile == "standard":
            for occluded, noisy in product((False, True), repeat=2):
                yield case_input(actor, scene, occluded, noisy, seed) | {"profile": profile}
            continue

        # Stress cases hold the actor for a longer period, with late detections or a
        # second intermittent outage and mildly underestimated measurement noise.
        case = case_input(actor, scene, False, True, seed) | {"profile": profile, "occluded": True}
        rng = np.random.default_rng(np.random.SeedSequence([727, seed, ACTORS.index(actor), SCENES.index(scene)]))
        center = case["true_center"]
        nearest = np.argmin(np.abs(center[:, 1] + rng.uniform(.45, 1.5)))
        onset = max(.75, nearest * DT - rng.uniform(.5, 1.65))
        if profile == "long_dropout":
            slow = 1. - rng.uniform(.85, .99) * np.exp(-.5 * ((TIMES - nearest * DT) / 1.3) ** 2)
            center = center[0] + np.vstack((np.zeros(2), np.cumsum(np.diff(center, axis=0) * slow[:-1, None], axis=0)))
            missing = (TIMES >= onset) & (TIMES < onset + rng.uniform(2.8, 4.6))
        else:
            missing = ((TIMES >= onset) & (TIMES < onset + 1.25)) | (
                (TIMES >= onset + 1.75) & (TIMES < onset + 3.25))
            center = center.copy()
            center[:, 0] += rng.uniform(-.7, .7) * (1. + np.tanh((TIMES - onset - 1.) / .65)) / 2.
        vel = np.gradient(center, axis=0)
        case.update(true_center=center, heading=np.arctan2(vel[:, 1], vel[:, 0]),
                    measurements=center + rng.normal(size=center.shape) * (.24, .33), missing=missing)
        yield case


def visibility(case):
    age, memory = 0., 0.
    seen = 2
    for missing in case["missing"]:
        if missing:
            age += DT
            memory = min(1., age / .75)
            seen = 0
        else:
            age = 0.
            memory *= .65
            seen = min(2, seen + 1)
        yield age, seen, memory


def buffer(track, case, setting, memory):
    center, axes, sigma, _, _ = track
    actor = case["actor"]
    if setting.estimator == "fixed":
        return np.full_like(sigma, setting.scale)
    if setting.estimator.startswith("old"):
        pos_sigma = np.sqrt((axes ** 2) @ (np.array(case["noise"]) ** 2))
        vel_sigma = FIT_SIGMA_V[case["noisy"]]
        pad = BASE_PAD + 2. * setting.scale * np.hypot(pos_sigma, PREDICT[:, None] * vel_sigma)
        if setting.estimator == "old_circle":
            radii = RADIUS + FOOTPRINT[actor][0] + pad
            pad = np.repeat(np.sqrt(radii[:, :1] * radii[:, 1:]), 2, axis=1) - RADIUS - FOOTPRINT[actor][0]
        return pad
    return BASE_PAD + (setting.scale + setting.loss_boost * memory) * sigma


def valid_geometry(xs, center, axes, half_lengths, ellipse):
    if not ellipse:
        return signed_gap(xs, center[:, None, :], axes, half_lengths[:, None, :]) >= .015
    offsets = np.stack((xs - center[:, None, 0], np.broadcast_to(-center[:, None, 1], xs.shape)), axis=-1)
    local = offsets @ axes.T
    return np.sum((local / half_lengths[:, None, :]) ** 2, axis=-1) >= 1.


def take_step(x, speed, track, case, setting, pad, stale, cap, observed_clear):
    actor = case["actor"]
    if setting.estimator == "stop":
        return *stop_line(x, speed, track, actor), False
    if setting.estimator == "previous":
        return *plan(x, speed, track, "adaptive", PRIOR_SCALE[actor], np.array(FOOTPRINT[actor]), cap), False

    centers, axes, _, _, _ = track
    age, seen, _ = stale
    rear, yvar = rear_edge(track, actor)
    line = HOLD_LINE[actor]
    # The dropout interlock prevents a new entry when the crossing is unresolved.
    # An already committed robot continues replanning with its geometric constraints.
    unclear = not observed_clear if setting.observed_release else rear - np.sqrt(yvar) <= .55
    held = (setting.gate > 0. and x <= line and unclear
            and (age >= setting.gate or (age == 0. and seen < 2)))
    xs, vs = candidate_paths(x, speed, cap)
    ellipse = actor == "pedestrian" and setting.estimator != "fixed"
    halves = np.asarray(FOOTPRINT[actor]) + pad + (RADIUS if ellipse else 0.)
    # Candidate motion uses constant acceleration inside each interval.
    mid = xs[:-1] + DT * (.375 * vs[:-1] + .125 * vs[1:])
    valid = valid_geometry(xs, centers, axes, halves, ellipse)[1:].all(axis=0)
    valid &= valid_geometry(mid, .5 * (centers[:-1] + centers[1:]), axes,
                            .5 * (halves[:-1] + halves[1:]), ellipse).all(axis=0)
    if held:
        valid &= xs[-1] <= line + 1e-8
    if not valid.any():
        braking = max(0., speed - BRAKE * DT)
        return x + .5 * DT * (speed + braking), braking, True, held
    effort = np.sum(np.diff(vs[:PLAN + 1], axis=0) ** 2, axis=0)
    cost = GOAL - np.minimum(xs[PLAN], GOAL) + COST_WEIGHT * effort
    k = int(np.argmin(np.where(valid, cost, np.inf)))
    return float(xs[1, k]), float(vs[1, k]), False, held


def truth_arrays(case):
    centers = case["true_center"]
    angles = case["heading"]
    centers = centers[:-1, None, :] + np.diff(centers, axis=0)[:, None, :] * AUDIT[:, None]
    angles = angles[:-1, None] + np.diff(angles)[:, None] * AUDIT
    axes = np.stack((np.stack((np.cos(angles), np.sin(angles)), axis=-1),
                     np.stack((-np.sin(angles), np.cos(angles)), axis=-1)), axis=2)
    return centers, axes


def measure_gap(actor, center, axes, x, before, speed):
    curve = x + DT * (before * AUDIT + .5 * (speed - before) * AUDIT ** 2)
    if actor == "pedestrian":
        return float(np.hypot(curve - center[:, 0], center[:, 1]).min() - RADIUS - FOOTPRINT[actor][0])
    return float(signed_gap(curve, center, axes, np.array(FOOTPRINT[actor])).min())


def decision_state(actor, x, speed, track, age):
    rear, yvar = rear_edge(track, actor)
    return (ACTORS.index(actor), bisect_right((-4.5, -2.7, -1.2, .4), x),
            bisect_right((.18, .75), speed), bisect_right((-3., -1., .50, 1.45), rear),
            int(age > 0. or yvar > .09))


def run(case, shared, setting, policy=None, explore=False, log=False):
    tracks, stale, (cx, ax) = shared
    actor = case["actor"]
    rng = np.random.default_rng(np.random.SeedSequence([1519, case["seed"], SCENES.index(case["scene"]),
                                                       ACTORS.index(actor), int(case["occluded"]), int(case["noisy"])]))
    x, speed = START, 0.
    minimum = float("inf")
    status = "timeout"
    action = reward = 0
    last = None
    samples = []
    waiting = holds = fallbacks = 0
    proposals = [0, 0, 0]
    trace = [(x, speed)]
    history = []
    observed_clear = False
    for k, (track, visibility_state) in enumerate(zip(tracks[:N], stale[:N], strict=True)):
        age, seen, memory = visibility_state
        if age == 0. and seen >= 2:
            rear, yvar = rear_edge(track, actor)
            observed_clear = rear - np.sqrt(yvar) > .55
        if k % 3 == 0:
            state = decision_state(actor, x, speed, track, age)
            if explore and last is not None:
                samples.append((*last, reward, state))
            rear, _ = rear_edge(track, actor)
            relevant = -5.75 < x < 1.1 and rear < 1.55
            action = 0
            if relevant and explore:
                action = int(rng.choice(3, p=(.48, .30, .22)))
            elif relevant and policy is not None:
                action = policy.get(state, 0)
            if relevant:
                proposals[action] += 1
            last = (state, action)
            reward = 0.
        pad = buffer(track, case, setting, memory)
        new, velocity, fallback, held = take_step(
            x, speed, track, case, setting, pad, visibility_state, CAPS[action], observed_clear)
        gap = measure_gap(actor, cx[k], ax[k], x, speed, velocity)
        minimum = min(gap, minimum)
        reward -= DT + 2.7 * DT * max(0., GAP - gap)
        x, speed = new, velocity
        waiting += int(speed <= .05)
        holds += int(held)
        fallbacks += int(fallback)
        if log:
            trace.append((x, speed))
            history.append((action, int(held), int(fallback)))
        if gap <= 0.:
            status = "contact"
            reward -= 70.
        elif x >= GOAL:
            status = "arrived"
            reward += 2.
        if status != "timeout":
            break
    if explore:
        samples.append((*last, reward - 18. * (status == "timeout"), None))
        return samples
    row = {"status": status, "time_s": (k + 1) * DT, "clearance_m": round(minimum, 8),
           "stationary_s": waiting * DT, "guard_s": holds * DT, "fallbacks": fallbacks, "requests": proposals}
    if log:
        row.update(trajectory=trace, decisions=history)
    return row


def work(job):
    case, designs, log, explore = job
    shared = filter_motion(case), tuple(visibility(case)), truth_arrays(case)
    return {name: run(case, shared, settings[case["actor"]], policy=policy, explore=explore, log=log)
            for name, settings, policy in designs}


def evaluate(pool, batch, designs, *, log=False, explore=False):
    rows = {name: [] for name, _, _ in designs}
    for outputs in pool.map(work, ((case, designs, log, explore) for case in batch), chunksize=4):
        for name, outcome in outputs.items():
            rows[name].append(outcome)
    return rows


def summary(rows):
    arrived = [r for r in rows if r["status"] == "arrived"]
    return {
        "n": len(rows), "arrivals": len(arrived), "contacts": sum(r["status"] == "contact" for r in rows),
        "timeouts": sum(r["status"] == "timeout" for r in rows),
        "close": sum(r["clearance_m"] < GAP for r in arrived),
        "mean_capped_s": float(np.mean([r["time_s"] if r["status"] == "arrived" else LIMIT for r in rows])),
        "mean_stationary_s_arrived": float(np.mean([r["stationary_s"] for r in arrived])) if arrived else None,
        "p10_gap_m": float(np.quantile([r["clearance_m"] for r in rows], .10)),
        "guarded_trials": sum(r["guard_s"] > 0. for r in rows),
        "requests": np.sum([r["requests"] for r in rows], axis=0).tolist(),
    }


def bins(rows, batch, field):
    keys = sorted({case[field] for case in batch})
    return {str(key): {m: summary([r for r, case in zip(rr, batch, strict=True) if case[field] == key])
                       for m, rr in rows.items()} for key in keys}


def rank(result):
    return result["contacts"], result["timeouts"], result["close"], result["mean_capped_s"]


def shared(setting):
    return dict.fromkeys(ACTORS, setting)


def vectorize_cases(batch):
    return [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in c.items()} for c in batch]


def study(workers, smoke):
    # Splits and candidate grids are fixed in the experiment definition.
    counts = (2, 1, 2, 3, 2) if smoke else (16, 10, 12, 32, 24)
    ntrain, nstress_dev, nval, ntest, nstress = counts
    train = list(make_cases(51000, ntrain, "standard")) + list(make_cases(51500, ntrain, "long_dropout"))
    validation = (list(make_cases(53000, nval, "standard"))
                  + list(make_cases(53500, nstress_dev, "long_dropout"))
                  + list(make_cases(54000, nstress_dev, "intermittent")))
    grid = {
        **{f"fixed_{p}": Setting("fixed", p) for p in (.35, .60, .85, 1.10, 1.35)},
        **{f"old_{p}": Setting("old_ellipse", p) for p in (1., 1.4, 1.8, 2.2, 2.6)},
        **{f"a_{k}_{g}": Setting("adaptive", k, g) for k, g in product((.7, 1., 1.3, 1.6, 1.9), (0., .5, 1.))},
        **{f"v_{k}_{g}_{boost}": Setting("adaptive", k, g, boost)
           for k, g, boost in product((.7, .95, 1.15, 1.35), (0., .5), (.45, .90, 1.35))},
    }
    settings = [(name, shared(p), None) for name, p in grid.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        val_runs = evaluate(pool, validation, settings)
        val = {"all": {m: summary(rr) for m, rr in val_runs.items()}, **bins(val_runs, validation, "actor")}
        profile_val = bins(val_runs, validation, "profile")
        def select(prefix, actor, suffix=None):
            names = (m for m in grid if m.startswith(prefix) and (suffix is None or m.endswith(suffix)))
            return min(names, key=lambda m: rank(val[actor][m]))

        tuned_fixed = {a: grid[select("fixed_", a)] for a in ACTORS}
        tuned_old = {a: grid[select("old_", a)] for a in ACTORS}
        no_gate_tuned = {a: grid[select("a_", a, "_0.0")] for a in ACTORS}
        chosen_keys = {a: select(("a_", "v_"), a) for a in ACTORS}
        selected = {a: grid[m] for a, m in chosen_keys.items()}
        ungated = {a: Setting("adaptive", s.scale, loss_boost=s.loss_boost) for a, s in selected.items()}
        pooled = grid[select("a_", "all")]
        print("Frozen validation settings:", selected, "shared:", pooled, flush=True)
        branches = evaluate(pool, train, [("explore", selected, None)], explore=True)["explore"]
        transitions = [step for episode in branches for step in episode]
        table, _ = fit(transitions, support=5)
        print(f"Fitted RL policy from {len(transitions)} transitions across {len(train)} training runs.", flush=True)
        locked = {a: replace(s, observed_release=True) for a, s in selected.items()}
        methods = [
            ("stop_line", shared(Setting("stop")), None),
            ("fixed_margin", tuned_fixed, None),
            ("first_circle", shared(Setting("old_circle", 1.)), None),
            ("first_ellipse", shared(Setting("old_ellipse", 1.)), None),
            ("tuned_first_ellipse", tuned_old, None),
            ("previous_combined", shared(Setting("previous")), None),
            ("adaptive_tuned_no_gate", no_gate_tuned, None),
            ("no_loss_boost", {a: Setting("adaptive", s.scale, s.gate) for a, s in selected.items()}, None),
            ("same_buffer_no_gate", ungated, None),
            ("shared_setting", shared(pooled), None),
            ("proposed", selected, None),
            ("proposed_rl", selected, table),
            ("observed_release", locked, None),
            ("observed_release_rl", locked, table),
        ]
        test = list(make_cases(61000, ntest, "standard"))
        stress = list(make_cases(63000, nstress, "long_dropout")) + list(make_cases(63500, nstress, "intermittent"))
        trials = {}
        nconfirm = 2 if smoke else 16
        confirmation = (list(make_cases(66000, nconfirm, "standard"))
                        + list(make_cases(67000, nconfirm, "long_dropout"))
                        + list(make_cases(67500, nconfirm, "intermittent")))
        finalists = [m for m in methods if m[0] in
                     {"proposed", "proposed_rl", "previous_combined", "shared_setting", "tuned_first_ellipse",
                      "observed_release", "observed_release_rl"}]
        nverify = 2 if smoke else 18
        verification = (list(make_cases(69000, nverify, "standard"))
                        + list(make_cases(70000, nverify, "long_dropout"))
                        + list(make_cases(70500, nverify, "intermittent")))
        for label, batch, options in (("test", test, methods), ("stress", stress, methods),
                                      ("confirmation", confirmation, finalists),
                                      ("verification", verification, finalists)):
            rows = evaluate(pool, batch, options, log=True)
            print(label, len(batch), {m: tuple(s[k] for k in ("contacts","close","mean_capped_s"))
                                     for m, rr in rows.items() if (s := summary(rr))}, flush=True)
            trials[label] = {"cases": vectorize_cases(batch), "trials": rows}
    return {
        "settings": {name: {a: asdict(p) for a, p in config.items()} for name, config, _ in methods},
        "validation": val, "validation_by_profile": profile_val,
        "grid": {name: asdict(p) for name, p in grid.items()}, "chosen_keys": chosen_keys,
        "training_episodes": len(train), "validation_episodes": len(validation), "transitions": len(transitions),
        "rl_table": [[list(state), action] for state, action in sorted(table.items())], "batches": trials,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=DATA / "Trajectories.json.gz")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    result = study(args.workers, args.smoke)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    packed = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
    args.out.write_bytes(gzip.compress(packed, mtime=0))
