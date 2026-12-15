"""Replay the same test C trajectories with six controlled sensor outages.

The original sampled delay still determines actor motion, including restart.
Changing the mask changes only which observations the planner receives.
"""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from analyze import pairs_check, recheck
from model import DT, LIMIT, episode, perception
from study import (ACTUAL_SAMPLES, HERE, Mode, actor_occupies_band, get_graph,
                   rollout, summarize, write_csv)

DURATIONS = (1, 3, 5, 7, 9, 11)
METHODS = ("forecast_2d", "wait_2d", "both_2d", "envelope_2d", "approach_2d")
KEYS = ("layout", "kind", "level", "seed", "motion")
OUT = HERE / "Data" / "Outage"
SOURCE = HERE / "Data" / "FinalCheck" / "Raw.json.gz"


def simulate(inputs):
    case, designs, confidence = inputs
    args = [case[key] for key in KEYS]
    reference = episode(*args)
    assert reference.first_hidden == case["first_hidden"]
    assert reference.first_visible == case["first_visible"]
    np.testing.assert_array_equal(reference.reports, np.array(case["sensor_positions"], dtype=float))
    t = np.arange(LIMIT)[:, None] * DT + ACTUAL_SAMPLES
    p, theta = reference.trace_clock(t)
    actual = p, theta, actor_occupies_band(p[:, :, 0], theta[:, :, 0], reference.kind)
    results = []
    difference = 0.
    previous = None
    for seconds in DURATIONS:
        ep = episode(*args, outage_steps=seconds)
        # Exact trajectory matching also covers the other, always visible pedestrian.
        np.testing.assert_array_equal(ep.positions, reference.positions)
        np.testing.assert_array_equal(ep.angles, reference.angles)
        np.testing.assert_array_equal(ep.reports[:, 1], reference.reports[:, 1])
        first, end = ep.first_hidden, ep.first_visible
        assert first == reference.first_hidden and end - first == seconds
        assert np.isnan(ep.reports[first:end, 0]).all()
        assert np.isfinite(ep.reports[:first, 0]).all() and np.isfinite(ep.reports[end:, 0]).all()
        if previous is not None:
            np.testing.assert_array_equal(ep.reports[:first], previous.reports[:first])
            np.testing.assert_array_equal(ep.reports[end:], previous.reports[end:])
        previous = ep
        views = perception(ep)
        graph = get_graph(ep.layout, False)
        rows = {}
        for name, mode in designs.items():
            row = rollout(ep, graph, views, actual, mode, confidence)
            difference = max(difference, recheck(ep, row))
            rows[name] = row
        key = {k: case[k] for k in KEYS}
        key.update(first_hidden=first, first_visible=end,
                   sensor_positions=np.where(np.isfinite(ep.reports), ep.reports, None).tolist())
        results.append((key, rows))
    return results, difference


def dump_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(workers, out):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    with gzip.open(SOURCE, "rt") as f:
        source = json.load(f)
    designs = {m: Mode(**source["methods"][m]) for m in METHODS}
    cases = source["cases"]
    assert len(cases) == 512
    assert len({tuple(c[k] for k in KEYS) for c, _ in cases}) == len(cases)
    all_rows = {t: [] for t in DURATIONS}
    max_delta = 0.
    matches = 0
    inputs = ((c, designs, source["confidence"]) for c, _ in cases)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (outputs, error) in enumerate(pool.map(simulate, inputs, chunksize=2)):
            max_delta = max(max_delta, error)
            orig, methods = cases[i]
            for duration, (key, rows) in zip(DURATIONS, outputs, strict=True):
                if duration == orig["first_visible"] - orig["first_hidden"]:
                    assert key == orig
                    for method, row in rows.items():
                        assert row == methods[method]
                        matches += 1
                all_rows[duration].append((key, rows))
            if (i + 1) % 32 == 0:
                print(f"{i+1}/{len(cases)} scenes replayed and checked", flush=True)
    stats = []
    for seconds, dataset in all_rows.items():
        assert pairs_check(dataset) == len(cases) // 2
        for name in METHODS:
            result = summarize([rows[name] for _, rows in dataset])
            stats.append(dict(outage_s=seconds, method=name, trials=result["n"],
                              arrivals=result["arrivals"], contacts=result["contacts"],
                              timeouts=result["timeouts"],
                              contact_pct=100 * result["contacts"] / result["n"],
                              mean_wait_s_arrived=result["mean_wait_s_arrived"],
                              mean_capped_s=result["mean_capped_s"],
                              close_arrivals=result["near"], occupied=result["occupied"]))
    audit = dict(cases=len(cases), durations_s=DURATIONS, methods=METHODS,
                 controller_runs=len(cases)*len(METHODS)*len(DURATIONS),
                 exact_original_run_matches=matches, samples_per_interval=503,
                 max_absolute_gap_discrepancy_m=max_delta)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "Trials.csv", [c for dataset in all_rows.values() for c in dataset])
    dump_csv(out / "Summary.csv", stats)
    (out / "Audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    # Compact action histories allow verification without saving duplicate sensor data.
    histories = [[seconds, [key[k] for k in KEYS], rows] for seconds, group in all_rows.items()
                 for key, rows in group]
    body = json.dumps(histories, separators=(",", ":"), allow_nan=False).encode()
    (out / "Trajectories.json.gz").write_bytes(gzip.compress(body, mtime=0))
    print(audit, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--out", type=Path, default=OUT)
    options = cli.parse_args()
    if options.workers < 1:
        cli.error("Use a positive number of workers")
    run(options.workers, options.out)
