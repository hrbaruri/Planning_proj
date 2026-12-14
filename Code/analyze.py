"""Audit saved paths at finer temporal resolution and regenerate tables and figures."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import median

import numpy as np

from model import ACTORS, BRAKE, DT, FOOTPRINT, GOAL, N, RADIUS, START, VMAX
from study import DATA, GAP, LIMIT, summary

ROOT = DATA.parent

def audit(case, r):
    trajectory = np.asarray(r["trajectory"])
    x, speed = trajectory.T
    steps = len(x) - 1
    assert x[0] == START and speed[0] == 0.
    assert 0 < steps <= N and r["time_s"] == DT * steps
    assert np.all(speed >= 0.) and np.all(speed <= VMAX + 1e-10)
    assert np.all(np.diff(speed) <= .72 * DT + 1e-10)
    assert np.all(np.diff(speed) >= -BRAKE * DT - 1e-10)
    np.testing.assert_allclose(np.diff(x), DT * (speed[:-1] + speed[1:]) / 2., atol=1e-10)
    assert len(r["decisions"]) == steps
    assert r["fallbacks"] == sum(d[2] for d in r["decisions"])
    assert r["guard_s"] == DT * sum(d[1] for d in r["decisions"])
    assert r["stationary_s"] == DT * np.count_nonzero(speed[1:] <= .05)
    t = np.linspace(0, 1, 201)
    px = x[:-1, None] + DT * (speed[:-1, None] * t + np.diff(speed)[:, None] * t ** 2 / 2.)
    truth = np.asarray(case["true_center"])[:len(x)]
    center = truth[:-1, None, :] + np.diff(truth, axis=0)[:, None, :] * t[:, None]
    dx, dy = px - center[:, :, 0], -center[:, :, 1]
    a, b = FOOTPRINT[case["actor"]]
    if case["actor"] == "pedestrian":
        nearest = np.hypot(dx, dy) - a - RADIUS
    else:
        heading = np.asarray(case["heading"])[:len(x)]
        angle = heading[:-1, None] + np.diff(heading)[:, None] * t
        forward = np.abs(np.cos(angle) * dx + np.sin(angle) * dy) - a
        lateral = np.abs(-np.sin(angle) * dx + np.cos(angle) * dy) - b
        nearest = np.where((forward < 0) & (lateral < 0), np.maximum(forward, lateral),
                           np.hypot(np.maximum(forward, 0), np.maximum(lateral, 0))) - RADIUS
    gap = float(nearest.min())
    assert abs(gap - r["clearance_m"]) < .005, (gap, r["clearance_m"])
    base = "arrived" if x[-1] >= GOAL else "timeout"
    assert ("contact" if gap <= 0. else base) == r["status"], (case["seed"], r["status"], gap)
    if base == "arrived":
        assert x[-2] < GOAL
    elif r["status"] == "timeout":
        assert steps == N
    if r["status"] == "arrived":
        assert (gap < GAP) == (r["clearance_m"] < GAP), (case["seed"], gap, r["clearance_m"])
    return abs(gap - r["clearance_m"])


def paired(cases, left, right, seed=945):
    profiles = defaultdict(lambda: defaultdict(list))
    both = [(a, b) for a, b in zip(left, right, strict=True) if a["status"] == b["status"] == "arrived"]
    for c, a, b in zip(cases, left, right, strict=True):
        t1 = a["time_s"] if a["status"] == "arrived" else LIMIT
        t2 = b["time_s"] if b["status"] == "arrived" else LIMIT
        profiles[c["profile"]][c["seed"]].append(t1 - t2)
    rng = np.random.default_rng(seed)
    sums, sizes = np.zeros(5000), np.zeros(5000)
    total = 0.
    for blocks in profiles.values():
        values = np.asarray([sum(block) for block in blocks.values()])
        counts = np.asarray([len(block) for block in blocks.values()])
        draw = rng.integers(len(values), size=(5000, len(values)))
        sums += values[draw].sum(axis=1)
        sizes += counts[draw].sum(axis=1)
        total += values.sum()
    return {
        "joint_arrivals": len(both), "seed_blocks": sum(len(blocks) for blocks in profiles.values()),
        "mean_capped_difference_s": float(total / len(cases)),
        "bootstrap95_s": np.quantile(sums / sizes, [.025, .975]).tolist(),
        "median_joint_arrival_difference_s": median(a["time_s"] - b["time_s"] for a, b in both) if both else None,
        "median_joint_clearance_difference_m": median(a["clearance_m"] - b["clearance_m"] for a, b in both) if both else None,
    }


def group_rows(cases, rows, predicate):
    return [r for c, r in zip(cases, rows, strict=True) if predicate(c)]


def effect(cases, rows, actor, high):
    by_scene = defaultdict(dict)
    for c, r in zip(cases, rows, strict=True):
        if c["actor"] == actor and c["noisy"] == high:
            by_scene[(c["seed"], c["scene"])][c["occluded"]] = r
    pairs = list(by_scene.values())
    diff = [(p[True]["time_s"] if p[True]["status"] == "arrived" else LIMIT)
            - (p[False]["time_s"] if p[False]["status"] == "arrived" else LIMIT) for p in pairs]
    return {"pairs": len(pairs), "mean_extra_time_s": float(np.mean(diff)),
            "median_extra_time_s": float(np.median(diff))}


def summarize(result, out):
    stats = {k: result[k] for k in ("settings", "validation", "validation_by_profile", "grid", "chosen_keys",
                                    "training_episodes", "validation_episodes", "transitions")}
    stats["rl_states"] = len(result["rl_table"])
    stats["batches"] = {}
    count, max_error = 0, 0.
    with (out / "Trial_Metrics.csv").open("w", newline="") as file:
        fields = ["batch", "method", "actor", "scene", "profile", "seed", "occluded", "noisy",
                  "status", "time_s", "clearance_m", "stationary_s", "guard_s", "fallbacks"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        seen = {}
        for name, batch in result["batches"].items():
            cases, trials = batch["cases"], batch["trials"]
            case_ids = {(c["actor"], c["scene"], c["profile"], c["seed"], c["occluded"], c["noisy"]) for c in cases}
            assert len(case_ids) == len(cases)
            seen[name] = {c["seed"] for c in cases}
            for method, rows in trials.items():
                for c, r in zip(cases, rows, strict=True):
                    max_error = max(max_error, audit(c, r))
                    count += 1
                    writer.writerow({k: (c | r | {"batch": name, "method": method})[k] for k in fields})
            stats["batches"][name] = {
                "all": {m: summary(rr) for m, rr in trials.items()},
                **{a: {m: summary(group_rows(cases, rr, lambda c: c["actor"] == a)) for m, rr in trials.items()}
                   for a in ACTORS},
                "by_profile": {p: {m: summary(group_rows(cases, rr, lambda c: c["profile"] == p))
                                   for m, rr in trials.items()} for p in sorted({c["profile"] for c in cases})},
                "paired_vs_selected": {m: paired(cases, rr, trials["proposed"])
                                       for m, rr in trials.items() if m != "proposed"},
                "paired_vs_observed": {m: paired(cases, rr, trials["observed_release"])
                                       for m, rr in trials.items() if m != "observed_release"},
            }
        assert sum(len(s) for s in seen.values()) == len(set.union(*seen.values()))
    standard = result["batches"]["test"]
    stats["occlusion"] = {a: {str(high): effect(standard["cases"], standard["trials"]["observed_release"], a, high)
                             for high in (False, True)} for a in ACTORS}
    stats["audit"] = {"trajectories": count, "samples_per_interval": 201, "largest_gap_difference_m": max_error}
    return stats


def draw(stats, figures):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, panels = plt.subplots(1, 2, figsize=(7.05, 2.92), layout="constrained")
    colors = {"pedestrian": "#00747a", "tractor": "#a34a24"}
    markers = {0.: "o", .5: "s", 1.: "^"}
    panel = panels[0]
    for actor in ACTORS:
        for gate, marker in markers.items():
            settings = [(key, s) for key, s in stats["grid"].items() if s["estimator"] == "adaptive" and s["gate"] == gate]
            pp = [stats["validation"][actor][key] for key, _ in settings]
            panel.plot([r["mean_capped_s"] for r in pp], [r["p10_gap_m"] for r in pp], color=colors[actor],
                       marker=marker, alpha=.72, lw=1.1, ms=4)
        extra = [stats["validation"][actor][name] for name in stats["grid"] if name.startswith("v_")]
        panel.scatter([r["mean_capped_s"] for r in extra], [r["p10_gap_m"] for r in extra],
                      s=8, c=colors[actor], alpha=.3, linewidths=0)
        chosen = stats["validation"][actor][stats["chosen_keys"][actor]]
        panel.scatter(chosen["mean_capped_s"], chosen["p10_gap_m"], marker="*", s=118,
                      c=colors[actor], edgecolor="black", linewidth=.7, zorder=10)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=colors[a], label=a.capitalize()) for a in ACTORS]
    handles += [Line2D([], [], color=".28", marker=marker, linestyle="", label=f"{gate:g} s" if gate else "Off")
                for gate, marker in markers.items()]
    panel.legend(handles=handles, frameon=False, loc="upper left", fontsize=7, ncols=2)
    panel.set(xlabel="Mean capped traversal time (s)", ylabel="10th-percentile clearance (m)", title="(a) Validation trade-off")

    panel = panels[1]
    methods = ["stop_line", "previous_combined", "shared_setting", "observed_release", "observed_release_rl"]
    labels = ["Stop line", "Previous combined", "Shared setting", "Observation release", "Observation + RL"]
    levels = np.arange(len(methods))
    for j, (name, color) in enumerate((("test", "#4b8db9"), ("stress", "#cd7847"))):
        values = [stats["batches"][name]["all"][m]["mean_capped_s"] for m in methods]
        panel.barh(levels + (j - .5) * .32, values, height=.28, color=color, label=f"{name.capitalize()} set")
    panel.set(yticks=levels, yticklabels=labels, xlim=(0., 19.), xlabel="Mean capped traversal time (s)",
              title="(b) Frozen controller evaluation")
    panel.invert_yaxis()
    handles, names = panel.get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="outside lower center", ncols=2, fontsize=7)
    for ax in panels:
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(figures / "Tradeoff.pdf")
    fig.savefig(figures / "Tradeoff.png", dpi=220)
    plt.close(fig)


def diagnostic(payload, figures):
    import matplotlib.pyplot as plt

    batch = payload["batches"]["confirmation"]
    matches = [i for i, c in enumerate(batch["cases"])
               if c["seed"] == 67010 and c["actor"] == "pedestrian" and c["scene"] == "steady"]
    if not matches:
        return
    i, = matches
    case = batch["cases"][i]
    original = batch["trials"]["proposed"][i]
    revised = batch["trials"]["observed_release"][i]
    fig, ax = plt.subplots(figsize=(3.45, 2.12), layout="constrained")
    dropout = np.flatnonzero(case["missing"]) * DT
    ax.axvspan(dropout[0], dropout[-1] + DT, color="#e0e6ea", label="No detections")
    for row, name, color in [(original, "Forecast release", "#a34a24"), (revised, "Observed release", "#00747a")]:
        x = np.asarray(row["trajectory"])[:, 0]
        t = DT * np.arange(len(x))
        ax.plot(t, x, color=color, lw=1.5, label=name)
        if row["status"] == "contact":
            ax.scatter(t[-1], x[-1], color=color, marker="x", s=32, zorder=5)
    ax.axhline(-1.65, linestyle="--", color=".45", lw=.9, label="Hold line")
    ax.set(xlim=(2.5, 10.5), ylim=(-6., 1.), xlabel="Time (s)", ylabel="Robot position (m)")
    ax.legend(loc="lower right", fontsize=6.5, ncols=2, frameon=False)
    fig.savefig(figures / "Diagnostic_Crossing.pdf")
    fig.savefig(figures / "Diagnostic_Crossing.png", dpi=230)
    plt.close(fig)


def macros(stats, folder):
    values = {"AuditRuns": f"{stats['audit']['trajectories']:,}", "TrainCases": stats["training_episodes"],
              "ValCases": stats["validation_episodes"], "Transitions": f"{stats['transitions']:,}"}
    for name, prefix in (("test", "Test"), ("stress", "Stress"),
                         ("confirmation", "Conf"), ("verification", "Ver")):
        values[f"{prefix}Cases"] = stats["batches"][name]["all"]["observed_release"]["n"]
    with (folder / "Numbers.tex").open("w") as file:
        for k, v in values.items():
            file.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA / "Trajectories.json.gz")
    p.add_argument("--out", type=Path, default=DATA)
    p.add_argument("--figures", type=Path, default=ROOT / "Figures")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    payload = json.loads(gzip.decompress(args.input.read_bytes()))
    stats = summarize(payload, args.out)
    (args.out / "Summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    (args.out / "RL_Policy.json").write_text(json.dumps(payload["rl_table"], separators=(",", ":")) + "\n")
    draw(stats, args.figures)
    diagnostic(payload, args.figures)
    macros(stats, args.figures)
    print(f"Audited {stats['audit']['trajectories']:,} trajectories.")
