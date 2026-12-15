"""Measure primary-track errors on the 64 validation cases before and during track loss."""
import csv
from itertools import product

import numpy as np

from model import DT, KINDS, LAYOUTS, episode, filter_positions
from study import HERE, SPLIT


def diagnostics():
    rows = []
    keys = product(LAYOUTS, KINDS, ("standard", "stress"),
                   range(SPLIT["validation"], SPLIT["validation"] + 4), ("continues", "stops"))
    for layout, kind, level, seed, motion in keys:
        case = episode(layout, kind, level, seed, motion)
        states, covariance = filter_positions(case.reports[:, 0], case.noise_std[0])
        for stage, tick in (("last_reading", case.first_hidden - 1),
                            ("last_missed", case.first_visible - 1)):
            truth = case.trace_clock(tick * DT)[0][0]
            rows.append(dict(layout=layout, kind=kind, level=level, seed=seed, motion=motion,
                             stage=stage, tick=tick,
                             position_error_m=float(np.linalg.norm(states[tick, :, 0] - truth)),
                             sigma_x_m=float(covariance[tick, 0, 0, 0] ** 0.5),
                             sigma_y_m=float(covariance[tick, 1, 0, 0] ** 0.5)))
    return rows


if __name__ == "__main__":
    data = diagnostics()
    file = HERE / "Data" / "Filter_Diagnostics.csv"
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    for stage in ("last_reading", "last_missed"):
        for motion in ("continues", "stops"):
            subset = [r for r in data if r['stage'] == stage and r['motion'] == motion]
            print(stage, motion, "n =", len(subset))
            for field in ("position_error_m", "sigma_x_m", "sigma_y_m"):
                print(field, "median", np.median([r[field] for r in subset]))
