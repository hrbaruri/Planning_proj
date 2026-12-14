"""Replay frozen crossing controllers with one or three scripted pedestrians."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from model import (BRAKE, CAPS, DT, FOOTPRINT, GOAL, N, PLAN, RADIUS, START,
                   TIMES, VMAX, candidate_paths, filter_motion, rear_edge,
                   stop_line)
from study import (BASE_PAD, COST_WEIGHT, DATA, HOLD_LINE, PRIOR_SCALE, Setting,
                   buffer, decision_state, summary, valid_geometry, visibility)


STATIONS = (0., -2.9, 2.7)
BEHAVIORS = ("steady", "pause", "return")
ACTOR = "pedestrian"
HALF = np.asarray(FOOTPRINT[ACTOR])
FINE_STEPS = np.linspace(0., 1., 201)
DESIGNS = ()


def load_designs():
    settings = json.loads((DATA / "Summary.json").read_text())["settings"]
    table = {tuple(state): action for state, action in
             json.loads((DATA / "RL_Policy.json").read_text())}
    return tuple((name, Setting(**by_actor[ACTOR]), table if name.endswith("_rl") else None)
                 for name, by_actor in settings.items())


def pedestrian(seed, index, behavior):
    """Keep the same motion and sensor draws across matched conditions."""
    rng = np.random.default_rng(np.random.SeedSequence([314159, seed, index]))
    station = STATIONS[index]
    speed = rng.uniform(.98, 1.60)
    cruise_arrival = (station - START) / VMAX + VMAX / (2 * .72)
    crossing_time = cruise_arrival + rng.uniform(-2.0, 1.2)
    pause_at = crossing_time + rng.uniform(-.48, .33) / speed
    pause_for = rng.uniform(1.7, 3.5)
    outage_start = crossing_time - rng.uniform(.45, 1.75)
    outage_end = crossing_time + rng.uniform(1.65, 3.25)
    drift = rng.uniform(-.30, .30)
    elapsed = TIMES - crossing_time
    if behavior == "pause" and (index == 0 or rng.random() < .75):
        elapsed -= np.clip(TIMES - pause_at, 0., pause_for)
    detour = drift * np.tanh(elapsed / 1.3)
    if behavior == "return":
        return_time = cruise_arrival + rng.uniform(-.7, 2.1)
        first_crossing = max(.60, return_time - rng.uniform(3., 4.))
        turn = .5 * (first_crossing + return_time)
        elapsed = TIMES - first_crossing - 2. * np.maximum(TIMES - turn, 0.)
        detour = drift * np.tanh(elapsed / 1.3)
        outage_start = turn - rng.uniform(0., .45)
        outage_end = return_time + rng.uniform(.4, 1.3)
    center = np.column_stack((station + detour, speed * elapsed))
    noise = (.18, .24)
    measurements = center + rng.normal(size=center.shape) * noise
    missing = (TIMES >= outage_start) & (TIMES < outage_end)
    return {"actor": ACTOR, "station": station, "true_center": center,
            "noise": noise, "noisy": True, "measurements": measurements,
            "missing": missing}


def prepare(case, dropout):
    if not dropout:
        case = case | {"missing": np.zeros_like(case["missing"])}
    tracks = filter_motion(case)
    stale = list(visibility(case))
    rear_edges = [rear_edge(track, ACTOR) for track in tracks]
    release = []
    clear = False
    for (age, seen, _), (rear, var) in zip(stale, rear_edges, strict=True):
        if age == 0. and seen >= 2:
            clear = rear - np.sqrt(var) > .55
        release.append(clear)
    center = case["true_center"]
    fine_truth = center[:-1, None] + np.diff(center, axis=0)[:, None] * FINE_STEPS[:, None]
    return case, tracks, stale, rear_edges, release, fine_truth


def constraint(xs, midpoint, prepared, k, setting):
    case, tracks, stale, rear_edges, release, _ = prepared
    track = tracks[k]
    centers, axes, sigma, _, _ = track
    age, seen, memory = stale[k]
    rear, var = rear_edges[k]
    line = case["station"] + HOLD_LINE[ACTOR]
    clear = release[k] if setting.observed_release else rear - np.sqrt(var) > .55
    held = (setting.gate > 0. and xs[0, 0] <= line and not clear
            and (age >= setting.gate or (age == 0. and seen < 2)))
    ellipse = setting.estimator not in ("fixed", "previous")
    if setting.estimator == "previous":
        pad = BASE_PAD + PRIOR_SCALE[ACTOR] * sigma
        midpoint = .5 * (xs[:-1] + xs[1:])
    else:
        pad = buffer(track, case, setting, memory)
    halves = HALF + pad + (RADIUS if ellipse else 0.)
    valid = valid_geometry(xs, centers, axes, halves, ellipse)[1:].all(axis=0)
    valid &= valid_geometry(midpoint, .5 * (centers[:-1] + centers[1:]), axes,
                            .5 * (halves[:-1] + halves[1:]), ellipse).all(axis=0)
    if held:
        valid &= xs[-1] <= line + 1e-8
    return valid, bool(held)


def planned_step(x, speed, actors, k, setting, action):
    if setting.estimator == "stop":
        velocity = min(stop_line(x - case["station"], speed, tracks[k], ACTOR)[1]
                       for case, tracks, *_ in actors)
        return x + .5 * DT * (speed + velocity), velocity, False, False
    xs, vs = candidate_paths(x, speed, CAPS[action])
    midpoint = xs[:-1] + DT * (.375 * vs[:-1] + .125 * vs[1:])
    effort = np.sum(np.diff(vs[:PLAN + 1], axis=0) ** 2, axis=0)
    cost = GOAL - np.minimum(xs[PLAN], GOAL) + COST_WEIGHT * effort
    valid = np.ones(xs.shape[1], dtype=bool)
    held = False
    for pedestrian_data in actors:
        mask, restricted = constraint(xs, midpoint, pedestrian_data, k, setting)
        valid &= mask
        held |= restricted
    if not valid.any():
        velocity = max(0., speed - BRAKE * DT)
        return x + .5 * DT * (speed + velocity), velocity, True, held
    best = int(np.argmin(np.where(valid, cost, np.inf)))
    return float(xs[1, best]), float(vs[1, best]), False, held


def policy_action(actors, policy, k, x, speed, actions):
    for i, (case, tracks, stale, rear_edges, *_) in enumerate(actors):
        local_x = x - case["station"]
        if -5.75 < local_x < 1.1 and rear_edges[k][0] < 1.55:
            actions[i] = policy.get(decision_state(ACTOR, local_x, speed, tracks[k], stale[k][0]), 0)
        elif len(actors) > 1 and local_x >= 1.1:
            actions[i] = 0
    return max(actions)


def simulate(actors, setting, policy):
    x, speed = START, 0.
    status = "timeout"
    minimum = float("inf")
    contact_station = None
    contact_missing = None
    contact_age_s = None
    waiting = holds = fallbacks = 0
    action = 0
    requests = [0, 0, 0]
    actor_actions = [0] * len(actors)
    trace = [(x, speed)]
    centers = np.stack([actor[-1] for actor in actors], axis=1)
    for k in range(N):
        if k % 3 == 0 and policy is not None:
            action = policy_action(actors, policy, k, x, speed, actor_actions)
            requests[action] += 1
        new, velocity, fallback, held = planned_step(x, speed, actors, k, setting, action)
        curve = x + DT * (speed * FINE_STEPS + .5 * (velocity - speed) * FINE_STEPS ** 2)
        gaps = np.hypot(curve - centers[k, :, :, 0], centers[k, :, :, 1]) - RADIUS - HALF[0]
        minimum = min(minimum, float(gaps.min()))
        waiting += velocity <= .05
        holds += held
        fallbacks += fallback
        trace.append((new, velocity))
        collisions = np.argwhere(gaps.T <= 0.)
        if collisions.size:
            status = "contact"
            index = collisions[0, 1]
            contact_station = actors[index][0]["station"]
            contact_age_s = actors[index][2][k][0]
            contact_missing = bool(actors[index][0]["missing"][k])
            break
        if new >= GOAL:
            status = "arrived"
            break
        x, speed = new, velocity
    trace = np.asarray(trace)
    assert np.all((trace[:, 1] >= 0.) & (trace[:, 1] <= VMAX))
    assert np.all((-BRAKE * DT - 1e-9 <= np.diff(trace[:, 1]))
                  & (np.diff(trace[:, 1]) <= .72 * DT + 1e-9))
    np.testing.assert_allclose(np.diff(trace[:, 0]), .5 * DT * (trace[:-1, 1] + trace[1:, 1]),
                               atol=1e-9)
    return {"status": status, "time_s": (k + 1) * DT, "clearance_m": minimum,
            "stationary_s": waiting * DT, "guard_s": holds * DT, "fallbacks": fallbacks,
            "contact_station_m": contact_station, "contact_missing": contact_missing,
            "contact_track_age_s": contact_age_s, "requests": requests}, trace.tolist()


def initialize():
    global DESIGNS
    DESIGNS = load_designs()


def evaluate_seed(seed):
    results = []
    replays = []
    for behavior in BEHAVIORS:
        cases = [pedestrian(seed, i, behavior) for i in range(len(STATIONS))]
        for dropout in (False, True):
            prepared = [prepare(case, dropout) for case in cases]
            for name, setting, policy in DESIGNS:
                for count in (1, len(STATIONS)):
                    label = {"seed": seed, "pedestrians": count, "behavior": behavior, "dropout": dropout,
                             "method": name}
                    metrics, trace = simulate(prepared[:count], setting, policy)
                    results.append(label | metrics)
                    if metrics["status"] == "contact":
                        replays.append(label | {"trajectory": trace})
    return results, replays


def write_results(out, rows, replays):
    fields = list(rows[0])
    with (out / "Trial_Metrics.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    groups = []
    for count, behavior, dropout in product((1, len(STATIONS)), BEHAVIORS, (False, True)):
        condition = {"pedestrians": count, "behavior": behavior, "dropout": dropout}
        for name, _, _ in DESIGNS:
            matches = [r for r in rows if r["method"] == name and
                       all(r[k] == v for k, v in condition.items())]
            groups.append(condition | {"method": name} | summary(matches) |
                          {"contact_while_missing": sum(r["contact_missing"] is True for r in matches)})
    (out / "Summary.json").write_text(json.dumps(groups, indent=2, allow_nan=False) + "\n")
    packed = json.dumps(replays, separators=(",", ":"), allow_nan=False).encode()
    (out / "Contact_Replays.json.gz").write_bytes(gzip.compress(packed, mtime=0))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA / "Pedestrian_Stress")
    parser.add_argument("--first-seed", type=int, default=92000)
    parser.add_argument("--seeds", type=int, default=96)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.seeds, args.workers) < 1 or args.first_seed < 0:
        parser.error("Provide positive counts and a nonnegative first seed.")
    initialize()
    rows, replays = [], []
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    executor = (nullcontext() if args.workers == 1 else
                ProcessPoolExecutor(max_workers=args.workers, initializer=initialize))
    with executor as pool:
        batches = map(evaluate_seed, seeds) if pool is None else pool.map(evaluate_seed, seeds)
        for finished, (batch, collisions) in enumerate(batches, 1):
            rows.extend(batch)
            replays.extend(collisions)
            if finished % 8 == 0 or finished == args.seeds:
                print(f"{finished}/{args.seeds} seeds and {len(replays)} contact episodes", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    groups = write_results(args.out, rows, replays)
    print(f"{len(rows)} trials written to {args.out}")
    for group in groups:
        if group["behavior"] != "steady" and group["dropout"]:
            print(f"{group['pedestrians']} pedestrians, {group['behavior']}, {group['method']}: "
                  f"{group['contacts']} contacts, {group['timeouts']} timeouts, "
                  f"{group['mean_capped_s']:.2f} s capped time")


if __name__ == "__main__":
    main()
