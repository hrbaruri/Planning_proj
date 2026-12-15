"""Reconstruct the envelope controller's recorded contact from its saved run."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from model import CLEARANCE, DT, TICK_SAMPLES, episode, gap_to_actor, perception
from planner import STOP, Lattice, trajectory
from study import COVERAGE, HERE


def replay(raw_path, seed):
    with gzip.open(raw_path, "rt") as source:
        payload = json.load(source)
    mode = payload["methods"]["envelope_2d"]
    case, row = next(
        (case, rows["envelope_2d"]) for case, rows in payload["cases"]
        if case["seed"] == seed and rows["envelope_2d"]["status"] == "contact"
    )
    ep = episode(*[case[f] for f in ("layout", "kind", "level", "seed", "motion")])
    np.testing.assert_array_equal(np.array(case["sensor_positions"], dtype=float), ep.reports)
    views = perception(ep)
    graph = Lattice(ep.layout)
    plan_steps = []
    time_samples, ego_positions = [], []
    dx = np.linspace(0.0, DT, 1001)
    for k, (node, next_node, recorded) in enumerate(zip(
            row["states"][:-1], row["states"][1:], row["actions"], strict=True)):
        action, fallback, _ = graph.plan(node, views[k], payload["confidence"] < COVERAGE,
                                         mode["envelope"], mode["margin"], False, 0)
        assert action == recorded and graph.destinations[node, action] == next_node
        plan_steps.append(fallback)
        if k >= ep.first_visible - 1:
            time_samples.append(k * DT + dx)
            ego_positions.append(trajectory(graph.xy[node], graph.xy[next_node], graph.speed[node],
                                            graph.speed[next_node], dx))
    assert sum(plan_steps) == row["fallbacks"]
    t = np.concatenate(time_samples)
    robot = np.concatenate(ego_positions)
    truth, headings = ep.trace_clock(t)
    gap = gap_to_actor(robot, truth[:, 0], headings[:, 0], ep.kind)
    start, end = ep.first_visible, len(row["actions"])
    last = end - 1
    view = views[last]
    assert view.resume is not None
    assert row["actions"][start:end] == [STOP] * (end - start)
    assert all(plan_steps[start:end]) and len(set(row["states"][start:end + 1])) == 1
    assert abs(gap.min() - row["gap_m"]) < 1e-3
    return {
        "seed": seed,
        "detections_return_s": start * DT,
        "logged_end_s": end * DT,
        "first_sampled_contact_s": float(t[np.flatnonzero(gap <= 0.)[0]]),
        "stopped_at_m": graph.xy[row["states"][start]].tolist(),
        "fallback_ticks_s": [k * DT for k in range(start, end) if plan_steps[k]],
        "minimum_gap_m": float(gap.min()),
        "time_s": t.tolist(),
        "gap_m": gap.tolist(),
        "pedestrian_y_m": truth[:, 0, 1].tolist(),
        "measurement_times_s": (np.arange(start, end) * DT).tolist(),
        "measurement_y_m": ep.reports[start:end, 0, 1].tolist(),
        "forecast_times_s": (last * DT + TICK_SAMPLES * DT).tolist(),
        "continue_y_m": view.likely.center[0, :, 1].tolist(),
        "restart_y_m": view.resume.center[0, :, 1].tolist(),
    }


def render(result, filename):
    import matplotlib.pyplot as plt

    navy, blue, red, stroke = "#142b3c", "#087866", "#a44936", "#576e7c"
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "text.color": navy,
        "axes.labelcolor": navy, "xtick.color": stroke, "ytick.color": stroke,
        "axes.edgecolor": "#a7b9c3", "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, (position, gap) = plt.subplots(1, 2, figsize=(11.1, 3.65), layout="constrained")
    t, start, end = result["time_s"], result["detections_return_s"], result["logged_end_s"]
    for ax in (position, gap):
        ax.axvspan(t[0], start, color="#eaf0f3", lw=0)
        ax.axvline(start, color="#8f9fa9", lw=1.05, ls=":")
        ax.set_xlim(t[0], end + .12)
        ax.set_xticks(np.arange(t[0], end + 1))
        ax.set_xlabel("Time (s)")
        ax.grid(axis="y", color="#dde6ea", lw=.65)
        ax.set_axisbelow(True)

    position.set_title("Pedestrian position along the crossing", loc="left", fontweight="bold")
    position.plot(t, result["pedestrian_y_m"], lw=2.3, color=navy, label="Actual position")
    position.scatter(result["measurement_times_s"], result["measurement_y_m"], s=24,
                     fc="white", ec=stroke, lw=1.2, zorder=5, label="Sensor readings")
    f = result["forecast_times_s"]
    lo, hi = result["continue_y_m"], result["restart_y_m"]
    position.fill_between(f, lo, hi, color="#77ad9e", alpha=.32)
    position.plot(f, lo, color=blue, ls="--", lw=1.2)
    position.plot(f, hi, color=blue, ls="--", lw=1.2, label="Modeled positions from 13 s")
    position.set_ylim(4.87, 6.50)
    position.set_ylabel("Position along crossing (m)")
    position.legend(frameon=False, loc="upper left", fontsize=9, handlelength=2.4)

    gap.set_title("Measured clearance in simulation", loc="left", fontweight="bold")
    gap.plot(t, result["gap_m"], color=navy, linewidth=2.25)
    gap.axhline(CLEARANCE, color=blue, lw=1., ls="--")
    gap.axhline(0., color=red, lw=1.)
    gap.fill_between(t, result["gap_m"], 0., where=np.array(result["gap_m"]) <= 0.,
                     color="#dca494", alpha=.44)
    collision = result["first_sampled_contact_s"]
    gap.scatter([collision], [0.], marker="x", s=55, lw=2., color=red, zorder=6)
    gap.annotate("Contact begins", (collision, 0.), xytext=(12.17, -.21), color=red, fontsize=9.5,
                 arrowprops={"arrowstyle": "->", "lw": .83, "color": red})
    gap.text(10.03, .44, "0.40 m planning target", color=blue, fontsize=9)
    gap.text(11.04, .56, "Readings return", color=stroke, fontsize=9)
    gap.set_ylim(-.32, .64)
    gap.set_ylabel("Clearance (m)")
    fig.savefig(filename, dpi=220, facecolor="white")
    plt.close(fig)


def main(args):
    record = replay(args.input, args.seed)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    render(record, args.figure)
    print("Verified recorded first contact at approximately "
          f"{record['first_sampled_contact_s']:.3f} s and stationary fallback at "
          f"{record['fallback_ticks_s']} s.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=HERE / "Data" / "Raw.json.gz")
    cli.add_argument("--seed", type=int, default=49308)
    cli.add_argument("--output", type=Path, default=HERE / "Data" / "Failure_Replay.json")
    cli.add_argument("--figure", type=Path, default=HERE / "Figures" / "Failure_Replay.png")
    main(cli.parse_args())
