"""Run frozen 2D and line-constrained controllers on matched crossing cases."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from model import (BAND, CLEARANCE, DT, GRID, HOLD_X, KINDS, LAYOUTS, LIMIT, PED_RADIUS, RADIUS,
                   TRACTOR, VMAX, episode, gap_to_actor, perception)
from planner import Lattice, trajectory


HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "Data"
ACTUAL_SAMPLES = np.linspace(0., DT, 201)
COVERAGE = .90
DEFAULT_PROBABILITY = .60
SPLIT = {"validation": 41000, "train": 43000, "test": 49300}
LABELS = {
    "forecast_2d": "One forecast, 2D",
    "wait_2d": "Confirm before crossing, 2D",
    "both_2d": "Two forecasts, 2D",
    "envelope_2d": "Between forecasts, 2D",
    "envelope_rl": "Between forecasts + RL, 2D",
    "wait_line": "Confirm before crossing, line",
    "boxed_2d": "Enclosure without restart",
    "restart_2d": "Separate forecasts with restart",
    "wait_rl": "Confirm before crossing + RL, 2D",
    "forecast_line": "One forecast, line",
    "wait_line_rl": "Confirm before crossing + RL, line",
    "approach_2d": "Stop before release, 2D",
    "approach_line": "Stop before release, line",
}


@dataclass(frozen=True)
class Mode:
    margin: float
    confirm: bool = False
    coverage: bool = False
    envelope: bool = False
    line: bool = False
    rl: bool = False
    restart: bool = False
    approach: bool = False


def actor_occupies_band(center, angle, kind):
    low, high = BAND
    if kind == "pedestrian":
        nearest = np.maximum(0., np.maximum(low - center, center - high))
        return np.linalg.norm(nearest, axis=-1) <= PED_RADIUS
    half_box, middle = (high - low) / 2., (high + low) / 2.
    u = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    v = np.stack((-np.sin(angle), np.cos(angle)), axis=-1)
    d = center - middle
    ext = TRACTOR[0] * np.abs(u) + TRACTOR[1] * np.abs(v)
    pass_x_y = (np.abs(d) <= half_box + ext).all(axis=-1)
    pass_u = np.abs((d * u).sum(axis=-1)) <= TRACTOR[0] + np.abs(u) @ half_box
    pass_v = np.abs((d * v).sum(axis=-1)) <= TRACTOR[1] + np.abs(v) @ half_box
    return pass_x_y & pass_u & pass_v


def state_for_learning(graph, node, view, kind):
    x, y = graph.xy[node]
    center = view.likely.center[0, 0]
    return (KINDS.index(kind), int(not view.confirmed), int(graph.speed[node] > 0),
            int(x > HOLD_X), int(abs(center[1] - y) < 1.60))


def rollout(ep, graph, views, actual, design, confidence, policy=None, explore=False, log=True,
            *, main_footprints=None):
    rng = np.random.default_rng(np.random.SeedSequence([ep.seed, 5227, int(ep.motion == "stops")]))
    node = graph.initial
    actions, states, requests, transitions = [], [node], [0, 0, 0], []
    wait_s = 0.
    clearance = float("inf")
    fallback = override = 0
    entered = occupied_entries = 0
    status = "timeout"
    hit = None
    released = not design.approach
    for step, view in enumerate(views):
        x, y = graph.xy[node]
        state = state_for_learning(graph, node, view, ep.kind)
        relevant = 3.35 <= x <= 8.70 and view.likely.center[0, 0, 1] < 7.30
        action = 0
        if relevant:
            if explore:
                action = int(rng.choice(3, p=[.56, .28, .16]))
            elif policy is not None:
                action = policy.get(state, 0)
            requests[action] += 1
        check_both = design.coverage and confidence + 1e-10 < COVERAGE
        must_hold = design.confirm and not view.confirmed and x <= HOLD_X + 1e-8
        # A stop in either of the two staging columns releases the approach
        # constraint once the track is confirmed. No knowledge of the outage time.
        if design.approach and x <= HOLD_X + 1e-8:
            if not view.confirmed:
                released = False
            elif graph.speed[node] == 0. and x >= HOLD_X - GRID - 1e-8:
                released = True
        override_geometry = {} if main_footprints is None else {"main_footprint": main_footprints[step]}
        decision, emergency, overruled = graph.plan(
            node, view, check_both, design.envelope, design.margin,
            must_hold, action, design.restart, not released, **override_geometry)
        next_node = int(graph.destinations[node, decision])
        if next_node < 0:
            raise RuntimeError(f"No physical fallback from state {graph.q[node]}")
        path = trajectory(graph.xy[node], graph.xy[next_node], graph.speed[node], graph.speed[next_node], ACTUAL_SAMPLES)
        pos, angle, occupied = actual[0][step], actual[1][step], actual[2][step]
        primary = gap_to_actor(path, pos[:, 0], angle[:, 0], ep.kind)
        secondary = gap_to_actor(path, pos[:, 1], angle[:, 1], "pedestrian")
        gap = min(float(primary.min()), float(secondary.min()))
        clearance = min(clearance, gap)
        inside = ((path >= BAND[0]) & (path <= BAND[1])).all(axis=-1)
        entries = inside[1:] & ~inside[:-1]
        entered += int(entries.sum())
        occupied_entries += int((entries & occupied[1:]).sum())
        wait_s += DT * (node == next_node)
        fallback += int(emergency)
        override += int(overruled)
        actions.append(decision)
        states.append(next_node)
        reward = -DT - 3.5 * max(0., CLEARANCE - gap)
        reward += .14 * (graph.distance[node] - graph.distance[next_node])
        if gap <= 0.:
            status = "contact"
            frame = int(np.flatnonzero(np.minimum(primary, secondary) <= 0.)[0])
            hit = "primary" if primary[frame] <= secondary[frame] else "secondary"
            reward -= 60.
        elif next_node in graph.finals:
            status = "arrived"
            reward += 3.
        if explore and relevant:
            exhausted = step == len(views) - 1
            keep = status == "timeout" and not exhausted
            terminal_penalty = 18. if exhausted and status == "timeout" else 0.
            destination = state_for_learning(graph, next_node, views[step + 1], ep.kind) if keep else None
            transitions.append((state, action, reward - terminal_penalty, destination))
        node = next_node
        if status != "timeout":
            break
    if explore:
        return transitions
    side = graph.xy[states, 1]
    result = {
        "status": status, "hit": hit, "time_s": float((step + 1) * DT), "wait_s": float(wait_s),
        "gap_m": float(clearance), "crossing_entries": entered, "occupied_entries": occupied_entries,
        "length_m": float(np.linalg.norm(np.diff(graph.xy[states], axis=0), axis=-1).sum()),
        "detour": bool(np.max(np.abs(side - side[0])) > GRID),
        "fallbacks": fallback, "overrides": override, "requests": requests,
    }
    if log:
        result.update(states=[int(s) for s in states], actions=[int(a) for a in actions])
    return result


GRAPHS = {}


def get_graph(layout, line):
    key = layout, line
    if key not in GRAPHS:
        GRAPHS[key] = Lattice(layout, line)
    return GRAPHS[key]


def job(args):
    layout, kind, level, seed, motion, designs, confidence, policy, training, log = args
    ep = episode(layout, kind, level, seed, motion)
    views = perception(ep)
    t = np.arange(LIMIT)[:, None] * DT + ACTUAL_SAMPLES
    p, theta = ep.trace_clock(t)
    actual = p, theta, actor_occupies_band(p[:, :, 0], theta[:, :, 0], kind)
    outputs = {}
    for method, design in designs.items():
        if design.line and layout != "open_center":
            continue
        graph = get_graph(layout, design.line)
        outputs[method] = rollout(ep, graph, views, actual, design, confidence,
                                  policy=policy[method] if design.rl else None, explore=training, log=log)
    key = {"layout": layout, "kind": kind, "level": level, "seed": seed, "motion": motion,
           "first_hidden": ep.first_hidden, "first_visible": ep.first_visible}
    if log:
        key["sensor_positions"] = np.where(np.isfinite(ep.reports), ep.reports, None).tolist()
    return key, outputs


def batches(pool, first, n, designs, confidence=DEFAULT_PROBABILITY, policy=None, training=False, log=False):
    tests = product(LAYOUTS, KINDS, ("standard", "stress"), range(first, first + n), ("continues", "stops"))
    jobs = ((*case, designs, confidence, policy, training, log) for case in tests)
    results = []
    for case, outcomes in pool.map(job, jobs, chunksize=2):
        results.append((case, outcomes))
    return results


def fit(transitions, support=5, *, residuals=None):
    """Fit an empirical MDP from observed exploratory transitions and solve by value iteration."""
    counts = defaultdict(dict)
    for s, a, r, target in transitions:
        n, reward, dest = counts[s].get(a, (0, 0., Counter()))
        dest[target] += 1
        counts[s][a] = n + 1, reward + r, dest
    model = {s: {a: (reward / n, {t: c / n for t, c in dest.items()})
                 for a, (n, reward, dest) in entries.items() if n >= support}
             for s, entries in counts.items()}
    model = {s: entries for s, entries in model.items() if entries}
    values = dict.fromkeys(model, 0.)
    policy = {}
    for _ in range(160):
        updated = {}
        for state, actions in model.items():
            score = {a: r + .95 * sum(p * (0. if dst is None else values.get(dst, -3.))
                                       for dst, p in dist.items()) for a, (r, dist) in actions.items()}
            choice = max(score, key=lambda a: (score[a], -a))
            policy[state] = choice
            updated[state] = score[choice]
        residual = max((abs(values[s] - value) for s, value in updated.items()), default=0.)
        if residuals is not None:
            residuals.append(residual)
        if residual < 1e-5:
            break
        values = updated
    return policy


def summarize(rows):
    arrived = [r for r in rows if r["status"] == "arrived"]
    return {
        "n": len(rows), "arrivals": len(arrived), "contacts": sum(r["status"] == "contact" for r in rows),
        "timeouts": sum(r["status"] == "timeout" for r in rows),
        "near": sum(r["gap_m"] < CLEARANCE for r in arrived),
        "occupied": sum(r["occupied_entries"] > 0 for r in rows),
        "mean_capped_s": mean(r["time_s"] if r["status"] == "arrived" else LIMIT * DT for r in rows),
        "mean_s_arrived": mean(r["time_s"] for r in arrived) if arrived else None,
        "mean_wait_s_arrived": mean(r["wait_s"] for r in arrived) if arrived else None,
        "mean_path_m_arrived": mean(r["length_m"] for r in arrived) if arrived else None,
        "p10_gap_m": float(np.quantile([r["gap_m"] for r in rows], .10)),
        "detours": sum(r["detour"] for r in arrived),
        "requests": np.array([r["requests"] for r in rows], dtype=int).sum(axis=0).tolist(),
        "overrides": sum(r["overrides"] for r in rows),
    }


def metrics(dataset, condition=None):
    rows = defaultdict(list)
    for case, results in dataset:
        if condition is None or condition(case):
            for method, row in results.items():
                rows[method].append(row)
    return {method: summarize(rr) for method, rr in rows.items()}


def select_validation(stats):
    def rank(row):
        return row["contacts"], row["timeouts"], row["near"], row["mean_capped_s"]
    return min(stats, key=lambda name: rank(stats[name]))


def write_csv(path, dataset):
    with path.open("w", newline="") as file:
        fields = ["layout","kind","level","seed","motion","first_hidden","first_visible","method",
                  "status","hit","time_s","wait_s","gap_m","crossing_entries","occupied_entries",
                  "length_m","detour","fallbacks","overrides"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for case, rows in dataset:
            for name, row in rows.items():
                writer.writerow(case | row | {"method": name})


def launch(args):
    nval, ntrain, ntest = (1, 1, 1) if args.smoke else (
        args.validation_seeds, args.training_seeds, args.test_seeds)
    static = [.26, .49, .72]
    if args.margin is not None:
        static = [args.margin]
    val_modes = {str(k): Mode(k, coverage=True, envelope=True, restart=True) for k in static}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        validation = batches(pool, SPLIT["validation"], nval, val_modes)
        validation_stats = metrics(validation)
        margin = float(select_validation(validation_stats))
        print("Validation", json.dumps(validation_stats), "Selected", margin, flush=True)
        train = batches(pool, SPLIT["train"], ntrain, {
            "envelope_rl": Mode(margin, coverage=True, envelope=True, restart=True),
            "wait_rl": Mode(margin, confirm=True),
            "wait_line_rl": Mode(margin, confirm=True, line=True),
        }, training=True)
        transitions = {name: [step for _, outcome in train for step in outcome.get(name, [])]
                       for name in ("envelope_rl", "wait_rl", "wait_line_rl")}
        table = {name: fit(steps) for name, steps in transitions.items()}
        for name, policy in table.items():
            print(name, len(policy), "states from", len(transitions[name]), "decisions", flush=True)
        methods = {
            "forecast_2d": Mode(margin),
            "wait_2d": Mode(margin, confirm=True),
            "both_2d": Mode(margin, coverage=True),
            "envelope_2d": Mode(margin, coverage=True, envelope=True, restart=True),
            "envelope_rl": Mode(margin, coverage=True, envelope=True, restart=True, rl=True),
            "approach_2d": Mode(margin, confirm=True, approach=True),
            "approach_line": Mode(margin, confirm=True, approach=True, line=True),
            "boxed_2d": Mode(margin, coverage=True, envelope=True),
            "restart_2d": Mode(margin, coverage=True, restart=True),
            "wait_rl": Mode(margin, confirm=True, rl=True),
            "forecast_line": Mode(margin, line=True),
            "wait_line_rl": Mode(margin, confirm=True, line=True, rl=True),
            "wait_line": Mode(margin, confirm=True, line=True),
        }
        test = batches(pool, args.test_start, ntest, methods, policy=table, log=True)
    stats = metrics(test)
    print("Final comparison", json.dumps(stats, indent=2), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "split": SPLIT | {"test": args.test_start}, "counts": {"validation": len(validation), "train": len(train), "test": len(test)},
        "confidence": DEFAULT_PROBABILITY, "coverage": COVERAGE, "margin": margin,
        "validation": validation_stats, "decisions": {name: len(t) for name, t in transitions.items()},
        "policy": {name: [[list(k), v] for k, v in sorted(t.items())] for name, t in table.items()}, "methods": {k: asdict(v) for k, v in methods.items()},
        "stats": stats, "cases": test,
    }
    (args.out / "Raw.json.gz").write_bytes(gzip.compress(json.dumps(result, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    write_csv(args.out / "Trials.csv", test)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--validation-seeds", type=int, default=4)
    cli.add_argument("--training-seeds", type=int, default=12)
    cli.add_argument("--test-seeds", type=int, default=16)
    cli.add_argument("--test-start", type=int, default=SPLIT["test"])
    cli.add_argument("--margin", type=float)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if args.workers < 1 or min(args.validation_seeds, args.training_seeds, args.test_seeds) < 1:
        cli.error("Worker and seed counts must be positive")
    count = 1 if args.smoke else args.test_seeds
    train_count = 1 if args.smoke else args.training_seeds
    val_count = 1 if args.smoke else args.validation_seeds
    seeds = [set(range(SPLIT["validation"], SPLIT["validation"] + val_count)),
             set(range(SPLIT["train"], SPLIT["train"] + train_count)),
             set(range(args.test_start, args.test_start + count))]
    if len(set.union(*seeds)) < sum(map(len, seeds)):
        cli.error("Training, validation and test seeds must be disjoint")
    if args.margin is not None and (not np.isfinite(args.margin) or args.margin < 0):
        cli.error("Use a nonnegative finite uncertainty multiplier")
    if args.test_start < 0:
        cli.error("Seeds must be nonnegative")
    if args.smoke and args.out.resolve() == OUT.resolve():
        args.out = HERE / "smoke" / "data"
    launch(args)
