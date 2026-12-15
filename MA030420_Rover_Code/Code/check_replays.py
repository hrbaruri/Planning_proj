"""Cross-check the report figures against per-trial logs without rerunning the planner."""
import csv
import gzip
import json
from collections import defaultdict
from math import isclose
from statistics import median

import numpy as np

from filter_diagnostics import diagnostics
from model import DT, LIMIT, episode
from outage_study import DURATIONS, KEYS, METHODS, OUT, SOURCE
from study import HERE


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def stats(runs):
    n = len(runs)
    arrivals = [r for r in runs if r["status"] == "arrived"]
    contacts = sum(r["status"] == "contact" for r in runs)
    timeouts = sum(r["status"] == "timeout" for r in runs)
    assert len(arrivals) + contacts + timeouts == n
    return dict(trials=n, arrivals=len(arrivals), contacts=contacts, timeouts=timeouts,
                close_arrivals=sum(r["gap_m"] < 0.40 for r in arrivals),
                occupied=sum(r["occupied_entries"] > 0 for r in runs),
                contact_pct=100 * contacts / n,
                mean_wait_s_arrived=sum(r["wait_s"] for r in arrivals) / len(arrivals),
                mean_capped_s=(sum(r["time_s"] for r in arrivals) + (contacts + timeouts)*LIMIT*DT) / n)


def check():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    with gzip.open(SOURCE, "rt") as stream:
        cases = json.load(stream)["cases"]
    base = {tuple(key[k] for k in KEYS): (key, methods) for key, methods in cases}
    assert len(base) == len(cases) == 512
    table = [r for r in read_csv(HERE / "Data" / "Controller_Summary.csv")
             if r["set"] == "C" and r["method"] in METHODS]
    assert len(table) == len(METHODS)
    for r in table:
        values = stats([rows[r["method"]] for _, rows in cases])
        for column in ("trials", "contacts", "mean_capped_s"):
            assert isclose(float(r[column]), values[column], abs_tol=1e-10)
    with gzip.open(OUT / "Trajectories.json.gz", "rt") as stream:
        paths = json.load(stream)
    trial_rows = read_csv(OUT / "Trials.csv")
    assert len(paths) == len(DURATIONS)*len(cases)
    assert len(trial_rows) == len(paths)*len(METHODS)
    groups = defaultdict(list)
    already_checked = set()
    matching, n = 0, 0
    restarts, one_second = [], []
    for seconds, key, methods in paths:
        case = tuple(key)
        info, original = base[case]
        assert seconds in DURATIONS and (case, seconds) not in already_checked
        already_checked.add((case, seconds))
        assert set(methods) == set(METHODS)
        for name in METHODS:
            log = methods[name]
            expected = dict(info, first_visible=info["first_hidden"]+seconds, method=name)
            expected.update(log)
            for column, value in trial_rows[n].items():
                assert value == ("" if expected[column] is None else str(expected[column])), (n, column)
            if info["first_visible"] == info["first_hidden"] + seconds:
                assert log == original[name]
                matching += 1
            assert len(log["states"]) == len(log["actions"]) + 1
            assert log["time_s"] == DT * len(log["actions"])
            groups[seconds, name].append(log)
            if seconds == 1 and name in ("envelope_2d", "approach_2d") and log["status"] == "contact":
                assert log["time_s"] - DT >= expected["first_visible"]
                one_second.append((info["motion"], log["hit"]))
                if name == "envelope_2d":
                    scene = episode(*case, outage_steps=1)
                    stopped = np.flatnonzero(np.diff(scene.positions[:, 0, 1]) == 0.)
                    restart = scene.times[stopped[-1]+1]
                    restarts.append(restart - scene.first_visible*DT)
            n += 1
    summary = read_csv(OUT / "Summary.csv")
    assert len(groups) == len(summary) == len(DURATIONS)*len(METHODS)
    expected_keys = set(groups)
    for r in summary:
        k = (int(r["outage_s"]), r["method"])
        expected_keys.remove(k)
        assert len(groups[k]) == 512
        for column, value in stats(groups[k]).items():
            assert isclose(float(r[column]), value, abs_tol=1e-10), (k, column)
    assert not expected_keys
    audit = json.loads((OUT / "Audit.json").read_text())
    assert audit["controller_runs"] == n
    assert audit["exact_original_run_matches"] == matching
    print("Figure 2 and Figure 3 verified.", n, "runs.", matching, "unchanged results at matching durations.")
    for name in ("envelope_2d", "approach_2d"):
        num = sum(any(a >= 2 for a in rows[name]["actions"]) for key, rows in cases
                  if key["layout"] == "open_center")
        print(name, "open-map trials with a turn:", num)
    print("One-second contacts involving a stopped primary actor:",
          one_second.count(("stops", "primary")), "of", len(one_second))
    print("Enclosure restart delays after reacquisition (s):", [round(float(x), 3) for x in restarts])
    stored = read_csv(HERE / "Data" / "Filter_Diagnostics.csv")
    computed = diagnostics()
    for r, generated in zip(stored, computed, strict=True):
        for k, v in generated.items():
            if isinstance(v, float):
                assert isclose(v, float(r[k]), abs_tol=1e-10)
            else:
                assert str(v) == r[k]
    for stage in ("last_reading", "last_missed"):
        for motion in ("continues", "stops"):
            errors = [r["position_error_m"] for r in computed if r["stage"] == stage and r["motion"] == motion]
            print(stage, motion, "median error (m):", round(median(errors), 4))


if __name__ == "__main__":
    check()
