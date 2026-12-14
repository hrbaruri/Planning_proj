"""Plot contact rates and a matched failure replay from the pedestrian benchmark."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from pedestrian_stress import (BEHAVIORS, DATA, DT, HALF, RADIUS, STATIONS, TIMES,
                               load_designs, pedestrian, prepare, simulate)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


CONTROLLER = "observed_release"


def contact_plot(groups, out):
    fig, panels = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    positions = np.arange(len(BEHAVIORS))
    for ax, count in zip(panels, (1, len(STATIONS)), strict=True):
        ax.set_title(f"{count} pedestrian" + ("s" if count > 1 else ""))
        ax.set_xticks(positions, ["Continuous walk", "Pause", "Turn back"])
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        for lost, offset, color in [(False, -.18, "#167887"), (True, .18, "#b24a2d")]:
            rows = {g["behavior"]: g for g in groups if g["method"] == CONTROLLER
                    and g["pedestrians"] == count and g["dropout"] == lost}
            ordered = [rows[behavior] for behavior in BEHAVIORS]
            bars = ax.bar(positions + offset, [100 * g["contacts"] / g["n"] for g in ordered],
                          width=.34, color=color, label="Dropout" if lost else "Visible")
            ax.bar_label(bars, [f"{g['contacts']}/{g['n']}" for g in ordered], padding=3, fontsize=8)
    panels[0].set_ylabel("Episodes with contact (%)")
    panels[0].set_ylim(0, 110)
    panels[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Observation-based release under pedestrian stress")
    fig.savefig(out / "Contact_Rates.png", dpi=180)
    plt.close(fig)


def replay_plot(rows, out):
    selected = [r for r in rows if r["method"] == CONTROLLER and r["behavior"] == "return"
                and r["pedestrians"] == str(len(STATIONS))]
    visible_arrivals = {r["seed"] for r in selected if r["dropout"] == "False"
                        and r["status"] == "arrived"}
    failures = [r for r in selected if r["contact_missing"] == "True"
                and r["seed"] in visible_arrivals]
    if not failures:
        return
    row = min(failures, key=lambda r: (-float(r["contact_station_m"]), int(r["seed"])))
    seed = int(row["seed"])
    station = float(row["contact_station_m"])
    _, setting, policy = next(design for design in load_designs() if design[0] == CONTROLLER)
    cases = [pedestrian(seed, i, "return") for i in range(len(STATIONS))]
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    ax.set(xlabel="Time (s)", ylabel="Position along robot route (m)",
           title=f"Matched return-crossing replay · seed {seed}")
    ax.grid(alpha=.2)
    masked_times = TIMES[cases[STATIONS.index(station)]["missing"]]
    ax.axvspan(masked_times[0], masked_times[-1] + DT, color="#eae1ca", alpha=.7)
    for case in cases:
        px, py = case["true_center"].T
        total_radius = RADIUS + HALF[0]
        width = np.sqrt(np.maximum(0., total_radius ** 2 - py ** 2))
        ax.fill_between(TIMES, px - width, px + width, where=width > 0.,
                        interpolate=True, color="#77818a", alpha=.7)
    end = 0.
    for lost, color in ((False, "#167887"), (True, "#b24a2d")):
        metrics, trajectory = simulate([prepare(case, lost) for case in cases], setting, policy)
        positions = np.asarray(trajectory)[:, 0]
        t = DT * np.arange(len(positions))
        ax.plot(t, positions, color=color, linewidth=2)
        if metrics["status"] == "contact":
            ax.scatter(t[-1], positions[-1], marker="x", s=65, color=color, zorder=4)
        end = max(end, t[-1])
    ax.set_xlim(0., end + .5)
    ax.legend(handles=[Line2D([], [], color="#167887", label="Visible"),
                       Line2D([], [], color="#b24a2d", label="Dropout"),
                       Line2D([], [], color="#b24a2d", marker="x", linestyle="", label="Contact step"),
                       Patch(color="#77818a", label="Ground-truth occupied region"),
                       Patch(color="#eae1ca", label="Contact pedestrian's dropout")],
              frameon=False, loc="lower right", fontsize=8)
    fig.savefig(out / "Matched_Replay.png", dpi=180)
    plt.close(fig)
    print(f"Matched replay selected seed {seed} at station {station:g} m.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA / "Pedestrian_Stress")
    args = parser.parse_args()
    groups = json.loads((args.out / "Summary.json").read_text())
    with (args.out / "Trial_Metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    contact_plot(groups, args.out)
    replay_plot(rows, args.out)
