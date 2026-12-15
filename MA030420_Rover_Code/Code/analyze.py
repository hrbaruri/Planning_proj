"""Audit the recorded paths independently and generate the paper's figures and statistics."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from model import (BAND, CLEARANCE, DT, GOAL, GRID, HOLD_X, KINDS, LAYOUTS, LIMIT, NY,
                   PED_RADIUS, RADIUS, START, TRACTOR, VMAX, episode)
from study import HERE, LABELS, metrics


COLORS = {
    "forecast_2d": "#a44936",
    "wait_2d": "#54677d",
    "both_2d": "#a57a24",
    "envelope_2d": "#097d78",
    "envelope_rl": "#315786",
    "wait_line": "#8192a3",
    "approach_2d": "#622E72",
}
ORDER = ("forecast_2d", "wait_2d", "both_2d", "envelope_2d", "envelope_rl")
SHORT = {
    "forecast_2d": "One forecast",
    "wait_2d": "Confirm first",
    "both_2d": "Check both",
    "envelope_2d": "Full enclosure",
    "envelope_rl": "Enclosure + RL",
    "approach_2d": "Early stop",
}
PLOT_FONT = ["Times New Roman", "DejaVu Serif"]


def decode(state):
    head_v, v = divmod(state, 2)
    cell, angle = divmod(head_v, 4)
    x, y = divmod(cell, NY)
    return np.array([x, y]), angle, v


def recheck(ep, row):
    t = np.linspace(0., DT, 503)
    gap_min = float("inf")
    states = [decode(s) for s in row["states"]]
    position = np.array([s[0] for s in states]) * GRID
    orient = np.array([s[1] for s in states])
    speed = np.array([s[2] for s in states]) * VMAX
    assert np.array_equal(states[0][0], START) and states[0][1:] == (0, 0)
    assert all(a in (0,1,2,3) for a in row["actions"])
    assert row["status"] in ("arrived","timeout","contact")
    assert row["time_s"] == DT * len(row["actions"]) == DT * (len(states) - 1)
    assert abs(row["wait_s"] - DT * np.count_nonzero(np.diff(row["states"]) == 0)) < 1e-8
    for i, a in enumerate(row["actions"]):
        start, angle, moving = states[i]
        end, next_angle, next_moving = states[i + 1]
        delta = end - start
        if a >= 2:
            assert not moving and not next_moving and np.all(delta == 0)
            assert (next_angle - angle) % 4 == (1 if a == 2 else 3)
        else:
            assert next_angle == angle and next_moving == int(a == 0)
            u = np.round([np.cos(angle * np.pi / 2), np.sin(angle * np.pi / 2)]).astype(int)
            assert np.array_equal(delta, (moving + next_moving) * u)
    assert abs(np.linalg.norm(np.diff(position, axis=0), axis=1).sum() - row["length_m"]) < 1e-8
    assert row["detour"] == bool(np.max(np.abs(position[:, 1] - position[0, 1])) > GRID)
    assert np.all(np.abs(np.diff(speed)) <= .900001 * DT)
    assert np.all((orient >= 0) & (orient < 4))
    if row["status"] == "arrived":
        assert np.array_equal(states[-1][0], GOAL) and speed[-1] == 0.
    if row["status"] == "timeout":
        assert len(row["actions"]) == LIMIT

    # Independently integrate acceleration along the selected heading, including the endpoints.
    theta = orient[:-1] * np.pi / 2
    direction = np.column_stack((np.cos(theta), np.sin(theta)))
    distance = speed[:-1, None] * t + .5 * (np.diff(speed)[:, None] / DT) * t**2
    robot = position[:-1, None, :] + direction[:, None, :] * distance[:, :, None]
    np.testing.assert_allclose(robot[:, -1], position[1:], atol=1e-9)
    for x0, x1, y0, y1 in LAYOUTS[ep.layout]:
        dx = np.maximum(0., np.maximum(x0 - robot[..., 0], robot[..., 0] - x1))
        dy = np.maximum(0., np.maximum(y0 - robot[..., 1], robot[..., 1] - y1))
        assert np.min(np.hypot(dx, dy)) > RADIUS
    sample_times = np.arange(len(position) - 1)[:, None] * DT + t
    centers, yaws = ep.trace_clock(sample_times)
    diff = robot[:, :, None] - centers
    ped_gap = np.linalg.norm(diff[:, :, 1], axis=-1) - PED_RADIUS - RADIUS
    d = diff[:, :, 0]
    if ep.kind == "tractor":
        angle = yaws[:, :, 0]
        u = np.abs(d[..., 0] * np.cos(angle) + d[..., 1] * np.sin(angle)) - TRACTOR[0]
        v = np.abs(-d[..., 0] * np.sin(angle) + d[..., 1] * np.cos(angle)) - TRACTOR[1]
        tractor_gap = np.where((u <= 0.) & (v <= 0.), np.maximum(u, v),
                               np.hypot(np.maximum(u, 0.), np.maximum(v, 0.))) - RADIUS
        gap_min = float(min(ped_gap.min(), tractor_gap.min()))
    else:
        gap_min = float(min(ped_gap.min(), (np.linalg.norm(d, axis=-1) - PED_RADIUS - RADIUS).min()))
    if (gap_min <= 0.) != (row["status"] == "contact") or abs(gap_min - row["gap_m"]) > .002:
        raise AssertionError((ep.layout, ep.kind, ep.level, ep.seed, ep.motion, row["status"], gap_min, row["gap_m"]))
    if row["status"] == "arrived" and (gap_min < CLEARANCE) != (row["gap_m"] < CLEARANCE):
        raise AssertionError("The denser audit changed the close-arrival classification")
    return abs(gap_min - row["gap_m"])


def paired(dataset, left, right, condition=None):
    rows = [(c, m[left], m[right]) for c, m in dataset
            if left in m and right in m and (condition is None or condition(c))]
    blocks = defaultdict(list)
    for c, a, b in rows:
        a_time = a["time_s"] if a["status"] == "arrived" else LIMIT * DT
        b_time = b["time_s"] if b["status"] == "arrived" else LIMIT * DT
        blocks[c["seed"]].append([a_time - b_time, (a["status"] == "contact") - (b["status"] == "contact")])
    matrix = np.array([np.sum(v, axis=0) for v in blocks.values()])
    count = np.array([len(v) for v in blocks.values()])
    rng = np.random.default_rng(952)
    selection = rng.integers(len(count), size=(5000, len(count)))
    boot = (matrix[selection].sum(axis=1) / count[selection].sum(axis=1)[:, None])
    left_time = [a["time_s"] - b["time_s"] for _, a, b in rows if a["status"] == b["status"] == "arrived"]
    return {
        "n": len(rows),
        "time_diff_s": float(matrix.sum(axis=0)[0] / len(rows)),
        "time_ci_s": np.quantile(boot[:, 0], [.025, .975]).tolist(),
        "contact_delta": int(matrix.sum(axis=0)[1]),
        "contact_rate_delta_ci": np.quantile(boot[:, 1], [.025, .975]).tolist(),
        "avoided_contacts": sum(a["status"] != "contact" and b["status"] == "contact" for _, a, b in rows),
        "added_contacts": sum(a["status"] == "contact" and b["status"] != "contact" for _, a, b in rows),
        "joint_arrivals": len(left_time), "mean_time_joint_s": mean(left_time) if left_time else None,
    }


def pairs_check(dataset):
    grouped = defaultdict(dict)
    for case, outcomes in dataset:
        k = tuple(case[n] for n in ("layout", "kind", "level", "seed"))
        assert case["motion"] not in grouped[k], "Duplicate case"
        grouped[k][case["motion"]] = (case, outcomes)
    for (layout, kind, level, seed), pair in grouped.items():
        c, a = pair["continues"]
        d, b = pair["stops"]
        assert c["first_hidden"] == d["first_hidden"]
        assert c["first_visible"] == d["first_visible"]
        assert c["sensor_positions"][:c["first_hidden"]] == d["sensor_positions"][:d["first_hidden"]]
        assert set(a) == set(b)
        for method, row in a.items():
            n = min(len(row["states"]), len(b[method]["states"]), c["first_visible"] + 1)
            assert row["states"][:n] == b[method]["states"][:n]
    return len(grouped)


def analyze(payload):
    dat = payload["cases"]
    successes = {m: {"continues": [], "stops": []} for m in LABELS}
    full_audit, largest_error = 0, 0.
    failure = None
    for case, rows in dat:
        ep = episode(*[case[f] for f in ("layout", "kind", "level", "seed", "motion")])
        assert case["first_hidden"] == ep.first_hidden and case["first_visible"] == ep.first_visible
        np.testing.assert_array_equal(np.array(case["sensor_positions"], dtype=float), ep.reports)
        assert set(rows) == {m for m, mode in payload['methods'].items()
                             if not mode['line'] or ep.layout == 'open_center'}
        for method, row in rows.items():
            if payload['methods'][method]['line']:
                assert all(decode(i)[0][1] == START[1] for i in row['states'])
            full_audit += 1
            largest_error = max(largest_error, recheck(ep, row))
            successes[method][case["motion"]].append(row["status"] == "contact")
        if rows["envelope_2d"]["status"] == "contact" and failure is None:
            failure = {k: v for k, v in case.items() if k != "sensor_positions"} | {
                "end_time_s": rows["envelope_2d"]["time_s"], "hit": rows["envelope_2d"]["hit"],
                "gap_m": rows["envelope_2d"]["gap_m"],
            }
    assert len(dat) == payload["counts"]["test"]
    stats = metrics(dat)
    assert stats == payload["stats"]
    examples = [(c, r) for c, r in dat if r["forecast_2d"]["status"] == "contact"
                and r["wait_2d"]["status"] == r["envelope_2d"]["status"] == "arrived"]
    example = min(examples, key=lambda it: (it[0]["kind"] != "pedestrian",
                  it[1]["envelope_2d"]["time_s"] - it[1]["wait_2d"]["time_s"])) if examples else dat[0]
    config = {k: v for k, v in payload.items() if k not in ("cases", "stats")}
    config["case_pairs"] = pairs_check(dat)
    sensitivity = {}
    for m in ORDER[:2] + ("envelope_2d",):
        s = successes[m]
        sensitivity[m] = [
            [p, p * mean(s["continues"]) + (1. - p) * mean(s["stops"])]
            for p in (.50, .60, .75, .90)
        ]
    def crossed(case, r):
        x = [decode(i)[0][0] * GRID for i in r["states"]]
        return any(x[i] <= HOLD_X + 1e-8 < x[i+1] and case["first_hidden"] <= i <= case["first_visible"]
                   for i in range(len(x) - 1))

    crossings = {}
    for method, mode in payload["methods"].items():
        if mode["confirm"]:
            group = [r[method] for c, r in dat if method in r and crossed(c, r[method])]
            crossings[method] = {"unconfirmed_passages":len(group),
                                 "contacts_in_those_trials":sum(r["status"] == "contact" for r in group)}
    result = {
        "hold_line": crossings,
        "config": config, "all": stats, "audit": {"runs": full_audit, "samples_per_tick": 503,
                                                  "max_gap_delta_m": largest_error},
        "layout": {k: metrics(dat, lambda c: c["layout"] == k) for k in LAYOUTS},
        "actor": {k: metrics(dat, lambda c: c["kind"] == k) for k in KINDS},
        "level": {k: metrics(dat, lambda c: c["level"] == k) for k in ("standard", "stress")},
        "motion": {k: metrics(dat, lambda c: c["motion"] == k) for k in ("continues", "stops")},
        "paired": {
            "approach_vs_wait": paired(dat, "approach_2d", "wait_2d"),
            "approach_vs_enclosure": paired(dat, "approach_2d", "envelope_2d"),
            "approach_line_vs_wait_line": paired(dat, "approach_line", "wait_line"),
            "restart_separate_vs_both": paired(dat, "restart_2d", "both_2d"),
            "restart_enclosed_vs_boxed": paired(dat, "envelope_2d", "boxed_2d"),
            "enclosure_without_restart": paired(dat, "boxed_2d", "both_2d"),
            "enclosure_with_restart": paired(dat, "envelope_2d", "restart_2d"),
            "rl_vs_confirm": paired(dat, "wait_rl", "wait_2d"),
            "line_rl_vs_confirm": paired(dat, "wait_line_rl", "wait_line"),
            "line_confirm_vs_one": paired(dat, "wait_line", "forecast_line"),
            "envelope_vs_one": paired(dat, "envelope_2d", "forecast_2d"),
            "envelope_vs_wait": paired(dat, "envelope_2d", "wait_2d"),
            "envelope_vs_both": paired(dat, "envelope_2d", "both_2d"),
            "rl_vs_envelope": paired(dat, "envelope_rl", "envelope_2d"),
            "envelope_vs_line_open": paired(dat, "envelope_2d", "wait_line"),
            "wait_2d_vs_line_open": paired(dat, "wait_2d", "wait_line"),
        },
        "approach_vs_wait_by_map": {k: paired(dat, "approach_2d", "wait_2d",
                                           lambda c: c["layout"] == k) for k in LAYOUTS},
        "time_by_map": {k: paired(dat, "envelope_2d", "wait_2d",
                                    lambda c: c["layout"] == k) for k in LAYOUTS},
        "time_by_motion": {k: paired(dat, "envelope_2d", "wait_2d",
                                       lambda c: c["motion"] == k) for k in ("continues","stops")},
        "mixture_sensitivity": sensitivity,
        "envelope_failure": failure,
        "example": {k: v for k, v in example[0].items() if k != "sensor_positions"},
    }
    return result, example


def frame(ax, layout, full=True):
    from matplotlib.patches import Rectangle

    ax.set_xlim(.55, 14.5)
    ax.set_ylim(.6, 9.0)
    ax.set_aspect("equal")
    ax.set_xticks([2, 6, 10, 14])
    ax.set_yticks([2, 5, 8])
    ax.tick_params(length=2.3, labelsize=7)
    for x0, x1, y0, y1 in LAYOUTS[layout]:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#cbd3d9", ec="#8b9aa6", lw=.65))
    box = BAND[1] - BAND[0]
    ax.add_patch(Rectangle(BAND[0], *box, fc="#e9ddba", ec="none", alpha=.55))
    ax.axvline(HOLD_X, lw=.7, color="#6d7f89", ls=":", zorder=0)
    ax.scatter(*(np.array(START) * GRID), marker="s", s=18, c="#132d43", zorder=5)
    ax.scatter(*(np.array(GOAL) * GRID), marker="*", s=36, c="#132d43", zorder=5)
    if full:
        ax.text(START[0] * GRID, START[1] * GRID - .42, "Start", ha="center", va="top", fontsize=7)
        ax.text(GOAL[0] * GRID - .05, GOAL[1] * GRID - .47, "Goal", ha="center", va="top", fontsize=7)


def picture_layouts(out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.67), sharey=True, layout="constrained")
    for ax, (layout, title) in zip(axes, (("open_center", "Open center"), ("blocked_center", "Blocked center")), strict=True):
        frame(ax, layout)
        ax.annotate("", (7.7, 7.7), (7.7, 1.65), arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#87552d",
                                                            "linestyle": "--"})
        ax.annotate("", (12.35, 2.6), (12.35, 7.58), arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#546886",
                                                             "linestyle": ":"})
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    fig.savefig(out / "Layouts.png", dpi=250)
    plt.close(fig)


def picture_replay(out, example):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    case, rows = example
    ep = episode(*[case[k] for k in ("layout", "kind", "level", "seed", "motion")])
    fig, axes = plt.subplots(1, 3, figsize=(7.10, 2.67), sharex=True, sharey=True, layout="constrained")
    methods = ["forecast_2d", "wait_2d", "envelope_2d"]
    for ax, method in zip(axes, methods, strict=True):
        frame(ax, ep.layout, full=False)
        row = rows[method]
        path = np.array([decode(s)[0] for s in row["states"]]) * GRID
        true_xy, _ = ep.trace_clock(np.linspace(0., row["time_s"], 150))
        ax.plot(*true_xy[:, 0].T, "--", lw=1.1, color="#8f6c41")
        ax.plot(*true_xy[:, 1].T, ":", lw=1.0, color="#555e85")
        ax.plot(*path.T, c=COLORS[method], lw=1.8)
        if row["status"] == "contact":
            ax.scatter(*path[-1], color=COLORS[method], marker="x", s=24, zorder=6)
        ax.set_title(SHORT[method], fontsize=10)
        state_line = ("Contact by" if row["status"] == "contact" else "Arrival at") + f" {row['time_s']:.0f} s"
        ax.text(.05, .075, state_line, transform=ax.transAxes, fontsize=7, color=COLORS[method],
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8})
        ax.set_xlabel("x (m)", fontsize=8)
    axes[0].set_ylabel("y (m)", fontsize=8)
    fig.suptitle(f"{case['kind'].title()} case {case['seed']}  •  {case['level']} conditions  •  actor {case['motion']}", fontsize=9)
    fig.legend(handles=[
        Line2D([], [], lw=1.2, ls="--", color="#8f6c41", label="Hidden actor"),
        Line2D([], [], lw=1.1, ls=":", color="#555e85", label="Visible walker"),
        Line2D([], [], lw=1.7, color="#132d43", label="Executed robot path"),
    ], loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    fig.savefig(out / "Replay.png", dpi=250)
    plt.close(fig)


def picture_metrics(out, result, dataset):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained")
    methods = list(ORDER) + ["approach_2d"]
    x = np.arange(len(methods))
    ax = axes[0]
    colors = [COLORS[k] for k in methods]
    contacts = [result["all"][k]["contacts"] for k in methods]
    near = [result["all"][k]["near"] for k in methods]
    ax.barh(x - .18, contacts, color=colors, height=.28, label="Contacts")
    ax.barh(x + .18, near, edgecolor=colors, facecolor="none", linewidth=1.2, height=.28, label="Close arrivals")
    ax.set_yticks(x, [SHORT[k] for k in methods])
    ax.invert_yaxis()
    ax.set_xlabel(f"Trials (n = {result['all'][methods[0]]['n']} each)")
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    ax.set_title("Contacts and close arrivals", loc="left", fontsize=10)
    ax = axes[1]
    for method in ("forecast_2d", "wait_2d", "both_2d", "envelope_2d", "approach_2d"):
        gap = sorted(r[method]["gap_m"] for _, r in dataset)
        ax.step(gap, np.arange(1, len(gap) + 1) / len(gap), where="post",
                linewidth=1.3, color=COLORS[method], label=SHORT[method])
    ax.axvline(CLEARANCE, lw=.8, ls=":", color="#656e75")
    ax.set_xlim(min(-.45, min(row[m]["gap_m"] for _, row in dataset for m in methods) - .04), 2.2)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Minimum clearance (m)")
    ax.set_ylabel("Fraction of trials")
    ax.set_title("Clearance across the run", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=6.9, frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.20)
    fig.savefig(out / "Outcomes.png", dpi=250)
    plt.close(fig)


def main(args):
    with gzip.open(args.input, "rt") as file:
        payload = json.load(file)
    result, example = analyze(payload)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "Summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    args.figures.mkdir(parents=True, exist_ok=True)
    if args.stats_only:
        print("Independently audited", result["audit"]["runs"], "paths.")
        return
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": PLOT_FONT, "font.size": 8})
    picture_layouts(args.figures)
    picture_replay(args.figures, example)
    picture_metrics(args.figures, result, payload["cases"])
    print("Independently audited", result["audit"]["runs"], "paths.")
    print("Paired comparisons:", json.dumps(result["paired"], indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stats-only", action="store_true", help="Skip rendering plots")
    cli.add_argument("--input", type=Path, default=HERE / "Data" / "Raw.json.gz")
    cli.add_argument("--out", type=Path, default=HERE / "Data")
    cli.add_argument("--figures", type=Path, default=HERE / "Figures")
    if not __debug__:
        cli.error("Run the audit without -O so all checks are enabled.")
    main(cli.parse_args())
