"""Calibrate, evaluate and run matched split conformal crossing experiments."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from functools import partial
import gzip
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np

from analyze import recheck
from conformal import (AXES, BASELINES, COVERAGES, CP_METHODS, ENCLOSURE, MAX_MISSING, SCALES,
                       baseline_region, cp_scores, missing_group, planning_region, quantile)
from model import DT, FORECAST_TIMES, KINDS, LAYOUTS, LIMIT, TICK_SAMPLES, episode, perception
from study import (ACTUAL_SAMPLES, COVERAGE, DEFAULT_PROBABILITY, HERE, SPLIT, actor_occupies_band,
                   get_graph, rollout, summarize)


PILOT = range(100000, 100008)
CALIBRATION = range(110000, 110512)
PREVIOUS_TEST = range(120000, 120128)
TEST = range(130000, 130128)
PLANNER = TEST[:32]
LEGACY_RANGES = (range(SPLIT["validation"], SPLIT["validation"] + 4),
                 range(SPLIT["train"], SPLIT["train"] + 12),
                 range(SPLIT["test"], SPLIT["test"] + 16), range(60100, 60132), range(83100, 83132))
LEVELS, MOTIONS = ("standard", "stress"), ("continues", "stops")
ORIGIN_SALT, BOOTSTRAP_SALT = 770419, 770420
MIN_BLOCKS, GOAL_BLOCKS, N_RESAMPLES = 100, 200, 1000
GROUPS = range(MAX_MISSING + 1)
HORIZONS = range(1, len(FORECAST_TIMES) + 1)
MAIN_CP_CONFIGS = tuple(product(CP_METHODS, COVERAGES))
CONFIGS = tuple((m, None) for m in BASELINES) + MAIN_CP_CONFIGS
STAGES = ("calibrate", "evaluate", "rollout")
OUT = HERE / "Data" / "Conformal"
CASE_FIELDS = ("layout", "kind", "level", "seed", "motion")
ORIGIN_FIELDS = CASE_FIELDS + ("origin_tick", "time_missing", "d_group", "h")
TRIAL_FIELDS = (*CASE_FIELDS, "first_hidden", "first_visible", "method", "target_coverage", "status",
                "hit", "time_s", "capped_time_s", "wait_s", "gap_m", "length_m", "fallbacks",
                "occupied_entries", "detour", "crossing_entries")


def case_key(ep):
    return {field: getattr(ep, field) for field in CASE_FIELDS + ("first_hidden", "first_visible")}


def cases(seed):
    for layout, kind, level, motion in product(LAYOUTS, KINDS, LEVELS, MOTIONS):
        yield episode(layout, kind, level, seed, motion)


def candidates(seed):
    origins = defaultdict(list)
    ticks = np.arange(LIMIT)
    for index, ep in enumerate(cases(seed)):
        seen = np.isfinite(ep.reports[:LIMIT, 0]).all(axis=-1)
        missing = ticks - np.maximum.accumulate(np.where(seen, ticks, 0))
        for tick, d in enumerate(missing.tolist()):
            origins[missing_group(d)].append((index, tick, d, ep))
    return origins


def sample_origins(seed):
    views = {}
    for group, choices in sorted(candidates(seed).items()):
        rng = np.random.default_rng(np.random.SeedSequence([seed, ORIGIN_SALT, group]))
        index, tick, d, ep = choices[rng.integers(len(choices))]
        if index not in views:
            views[index] = perception(ep)
        view = views[index][tick]
        assert d == view.time_missing
        truth = ep.trace_clock(tick * DT + FORECAST_TIMES)[0][..., 0, :]
        origin = {**case_key(ep), "origin_tick": tick, "time_missing": d, "d_group": group,
                  "seen": int(view.seen), "confirmed": int(view.confirmed), "has_resume": int(view.resume is not None)}
        yield origin, view, truth


def config_fields(method, coverage):
    return {"method": method, "target_coverage": coverage / 100 if coverage is not None else None}


def calibration_block(seed):
    rows = []
    for origin, view, truth in sample_origins(seed):
        covered, _, _, _, _ = baseline_region(view, truth, "baseline_enclosure")
        for method, scores in cp_scores(view, truth).items():
            rows.extend({**origin, "method": method, "h": h, "score_m": float(score),
                         "n_hypotheses": scores.n_hypotheses, "region_shape": scores.shape,
                         "baseline_enclosure_covered": int(covered[h - 1]) if method == ENCLOSURE else None}
                        for h, score in zip(HORIZONS, scores.interval, strict=True))
    return rows


def cp_configs(matched_percent=None):
    configs = MAIN_CP_CONFIGS
    if matched_percent is not None and matched_percent not in COVERAGES:
        configs += ((ENCLOSURE, matched_percent),)
    return configs


def quantile_rows(rows, min_blocks, matched_percent=None):
    cells = defaultdict(dict)
    for row in rows:
        key = (row["method"], row["d_group"], row["h"])
        assert row["seed"] not in cells[key]
        cells[key][row["seed"]] = row["score_m"]
    results = []
    for method, d, h in product(CP_METHODS, GROUPS, HORIZONS):
        scores = sorted(cells[method, d, h].values())
        n = len(scores)
        assert n == 0 or (scores[0] >= 0 and np.isfinite(scores).all())
        previous = -1.
        for coverage in sorted(c for m, c in cp_configs(matched_percent) if m == method):
            k, q = quantile(scores, coverage)
            if q is not None:
                assert q == scores[k - 1] and q >= previous
                previous = q
            supported = q is not None and n >= min_blocks
            results.append({**config_fields(method, coverage), "h": h, "d_group": d,
                            "alpha": (100 - coverage) / 100, "n_cal_blocks": n, "k": k,
                            "q_m": q if supported else None, "supported": int(supported)})
    return results


def load_profiles(rows, matched_percent=None):
    profiles = {config: np.full((len(GROUPS), len(HORIZONS)), np.nan) for config in cp_configs(matched_percent)}
    cells = set()
    for row in rows:
        config = row["method"], int(round(100 * float(row["target_coverage"])))
        group, h = int(row["d_group"]), int(row["h"])
        assert group in GROUPS and h in HORIZONS and (config, group, h) not in cells
        cells.add((config, group, h))
        if int(row["supported"]):
            q = float(row["q_m"])
            assert np.isfinite(q) and q >= 0.
            profiles[config][group, h - 1] = q
    assert len(cells) == len(profiles) * len(GROUPS) * len(HORIZONS)
    return {key: q for key, q in profiles.items() if np.isfinite(q).all()}


def frozen_profiles(out, manifest):
    assert digest(out / "quantiles.csv") == manifest["quantiles_sha256"], "Frozen quantiles.csv was changed"
    with (out / "quantiles.csv").open(newline="") as file:
        return load_profiles(csv.DictReader(file), manifest["matched_coverage"]["target_percent"])


def prediction_block(seed, profiles):
    rows = []
    for origin, view, truth in sample_origins(seed):
        origin = {"split": "test", **origin}
        for method in BASELINES:
            covered, area, n, shape, widths = baseline_region(view, truth, method)
            rows.extend({**origin, **config_fields(method, None), "h": h, "q_m": None, "score_m": None,
                         "covered": int(covered[h - 1]), "area_m2": float(area[h - 1]),
                         "n_hypotheses": n, "region_shape": shape,
                         "region_along_m": float(widths[h - 1, 0]), "region_across_m": float(widths[h - 1, 1])}
                        for h in HORIZONS)
        scores = cp_scores(view, truth)
        for (method, coverage), profile in profiles.items():
            region = scores[method]
            q = profile[origin["d_group"]]
            widths, area = region.dimensions_and_area(q)
            covered = region.interval <= q
            rows.extend({**origin, **config_fields(method, coverage), "h": h, "q_m": float(q[h - 1]),
                         "score_m": float(region.interval[h - 1]), "covered": int(covered[h - 1]),
                         "area_m2": float(area[h - 1]), "n_hypotheses": region.n_hypotheses,
                         "region_shape": region.shape,
                         "region_along_m": float(widths[h - 1, 0]), "region_across_m": float(widths[h - 1, 1])}
                        for h in HORIZONS)
    return rows


def planner_case(ep, views, profiles, check_arrivals=False):
    t = np.arange(LIMIT)[:, None] * DT + ACTUAL_SAMPLES
    p, theta = ep.trace_clock(t)
    actual = p, theta, actor_occupies_band(p[:, :, 0], theta[:, :, 0], ep.kind)
    graph = get_graph(ep.layout, False)
    if check_arrivals:
        arrays = [ep.reports, *actual]
        arrays.extend(data for view in views for item in (view.likely, view.stopping, view.resume, view.secondary)
                      if item is not None for data in (item.center, item.axes, item.uncertainty))
        before = [sha256(array.tobytes()).digest() for array in arrays]
    results = {}
    for method, design in BASELINES.items():
        results[method, None] = rollout(ep, graph, views, actual, design, DEFAULT_PROBABILITY)
    groups = [missing_group(view.time_missing) for view in views]
    for (method, coverage), profile in profiles.items():
        footprints = [planning_region(view, method, profile[group]) for view, group in zip(views, groups)]
        results[method, coverage] = rollout(ep, graph, views, actual, BASELINES["baseline_cv"],
                                            DEFAULT_PROBABILITY, main_footprints=footprints)
    if check_arrivals:
        assert before == [sha256(array.tobytes()).digest() for array in arrays]
    errors = [recheck(ep, r) for (method, c), r in results.items()
              if check_arrivals or (method in CP_METHODS and r["status"] != "arrived")]
    rows = [{**case_key(ep), **config_fields(method, c), **{k: r[k] for k in TRIAL_FIELDS if k in r},
             "capped_time_s": r["time_s"] if r["status"] == "arrived" else LIMIT * DT,
             "requests": r["requests"], "overrides": r["overrides"]}
            for (method, c), r in results.items()]
    return rows, errors


def planner_block(seed, profiles):
    rows, checks = [], []
    for ep in cases(seed):
        # A single causal perception sequence and physical sample array feed all configurations.
        trials, errors = planner_case(ep, perception(ep), profiles)
        rows.extend(trials)
        checks.extend(errors)
    return rows, checks


def rows_by_config(rows, key_fields, configs):
    groups, keys = defaultdict(list), defaultdict(set)
    for row in rows:
        config = row["method"], row["target_coverage"]
        key = tuple(row[field] for field in key_fields)
        assert key not in keys[config], (config, key)
        keys[config].add(key)
        groups[config].append(row)
    assert set(groups) == {(m, c / 100 if c is not None else None) for m, c in configs}
    assert all(key_set == next(iter(keys.values())) for key_set in keys.values())
    return groups


class SeedBootstrap:
    """Reuse block resamples across matched methods and metrics."""

    def __init__(self, seeds):
        self.first, self.n = seeds.start, len(seeds)
        rng = np.random.default_rng(BOOTSTRAP_SALT)
        draws = rng.integers(self.n, size=(N_RESAMPLES, self.n))
        self.weights = np.stack([np.bincount(draw, minlength=self.n) for draw in draws])

    def intervals(self, rows, metrics):
        blocks = np.array([row["seed"] - self.first for row in rows], dtype=int)
        sizes = self.weights @ np.bincount(blocks, minlength=self.n)
        valid = sizes > 0
        totals = np.stack([np.bincount(blocks, weights=values, minlength=self.n) for values in metrics.values()])
        estimates = (self.weights @ totals.T)[valid] / sizes[valid, None]
        bounds = np.quantile(estimates, (.025, .975), axis=0).T
        return {f"{metric}_ci_{suffix}": float(value) for metric, pair in zip(metrics, bounds, strict=True)
                for suffix, value in zip(("low", "high"), pair, strict=True)}


def coverage_summaries(grouped):
    output = []
    bootstrap = SeedBootstrap(TEST)
    for (method, c), rows in grouped.items():
        summary_inputs = {("overall", None, None): rows}
        cells = defaultdict(list)
        for row in rows:
            cells["by_h_d", row["h"], row["d_group"]].append(row)
        for (scope, h, d), cell in (*summary_inputs.items(), *sorted(cells.items())):
            covered = [row["covered"] for row in cell]
            areas = [row["area_m2"] for row in cell]
            output.append({"method": method, "target_coverage": c, "scope": scope, "h": h, "d_group": d,
                           "n_records": len(cell), "n_seed_blocks": len({r["seed"] for r in cell}),
                           "n_covered": sum(covered), "empirical_coverage": sum(covered) / len(cell),
                           "mean_region_area_m2": float(np.mean(areas)),
                           **bootstrap.intervals(cell, {"coverage": covered, "area_m2": areas})})
    return output


def matched_coverage(out, grouped, selection):
    target = selection["target_percent"] / 100
    baseline = grouped["baseline_enclosure", None]
    cp = grouped[ENCLOSURE, target]
    assert all(tuple(b[k] for k in ORIGIN_FIELDS) == tuple(c[k] for k in ORIGIN_FIELDS)
               for b, c in zip(baseline, cp, strict=True))
    coverage_delta = [c["covered"] - b["covered"] for b, c in zip(baseline, cp, strict=True)]
    area_delta = [c["area_m2"] - b["area_m2"] for b, c in zip(baseline, cp, strict=True)]
    base_area = np.mean([b["area_m2"] for b in baseline])
    delta = np.mean(area_delta)
    write_csv(out / "matched_coverage_comparison.csv", [{
        "baseline_method": "baseline_enclosure", "cp_method": ENCLOSURE, "cp_target_coverage": target,
        "calibration_baseline_empirical_coverage": selection["baseline_empirical_coverage"],
        "n_offline_records": len(baseline), "n_offline_blocks": len({b["seed"] for b in baseline}),
        "baseline_empirical_coverage": np.mean([b["covered"] for b in baseline]),
        "cp_empirical_coverage": np.mean([c["covered"] for c in cp]),
        "cp_minus_baseline_coverage": np.mean(coverage_delta),
        "baseline_mean_region_area_m2": base_area, "cp_mean_region_area_m2": np.mean([c["area_m2"] for c in cp]),
        "cp_minus_baseline_area_m2": delta, "absolute_area_difference_m2": abs(delta),
        "cp_minus_baseline_area_fraction": delta / base_area,
        **SeedBootstrap(TEST).intervals(baseline, {"cp_minus_baseline_coverage": coverage_delta,
                                                  "cp_minus_baseline_area_m2": area_delta}),
    }])


def planner_summaries(grouped):
    output = []
    bootstrap = SeedBootstrap(PLANNER)
    expected = len(PLANNER) * len(LAYOUTS) * len(KINDS) * len(LEVELS) * len(MOTIONS)
    for (method, c), rows in grouped.items():
        stats = summarize(rows)
        n = len(rows)
        blocks = {r["seed"] for r in rows}
        assert n == expected and blocks == set(PLANNER)
        assert stats["contacts"] + stats["arrivals"] + stats["timeouts"] == n
        assert all(r["capped_time_s"] == LIMIT * DT for r in rows if r["status"] != "arrived")
        output.append({"method": method, "target_coverage": c, "n_trials": n, "n_seed_blocks": len(blocks),
                       "contacts": stats["contacts"], "collision_rate": stats["contacts"] / n,
                       "arrivals": stats["arrivals"], "success_rate": stats["arrivals"] / n,
                       "timeouts": stats["timeouts"], "timeout_rate": stats["timeouts"] / n,
                       "mean_capped_s": stats["mean_capped_s"], "mean_s_arrived": stats["mean_s_arrived"],
                       "near": stats["near"], "mean_fallbacks": float(np.mean([r["fallbacks"] for r in rows])),
                       **bootstrap.intervals(rows, {"collision_rate": [r["status"] == "contact" for r in rows],
                                                    "capped_s": [r["capped_time_s"] for r in rows]})})
    return output


def comparison(out, predictions, planner=()):
    eval_method = {(r["method"], float(r["target_coverage"]) if r["target_coverage"] else None): r
                   for r in predictions if r["scope"] == "overall"}
    plan_method = {(r["method"], r["target_coverage"]): r for r in planner}
    rows = []
    for method, c in (*((m, None) for m in BASELINES), *((m, .90) for m in CP_METHODS)):
        offline, online = eval_method.get((method, c), {}), plan_method.get((method, c), {})
        rows.append({"method": method, "target_coverage": c,
                     **{k: offline.get(k) for k in ("empirical_coverage", "mean_region_area_m2")},
                     **{k: online.get(k) for k in ("collision_rate", "mean_capped_s", "success_rate", "timeout_rate")},
                     "n_offline_records": offline.get("n_records"), "n_offline_blocks": offline.get("n_seed_blocks"),
                     "n_planner_trials": online.get("n_trials"), "n_planner_blocks": online.get("n_seed_blocks"),
                     "planner_status": "complete" if online else "pending" if not planner else "unsupported"})
    write_csv(out / "comparison_table.csv", rows)


def write_csv(path, rows):
    part = path.with_name(path.name + ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(part, "wt", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)


def write_json(path, value):
    part = path.with_name(path.name + ".tmp")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    part.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_hashes():
    return {str(path.relative_to(HERE)): digest(path)
            for path in (*sorted((HERE / "Code").glob("*.py")), HERE / "requirements.txt")}


def run_metadata():
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    splits = {"pilot": PILOT, "calibration": CALIBRATION, "offline_test": TEST, "planner_test": PLANNER}
    return {"base_git_commit": base, "source_sha256": source_hashes(), "python": sys.version, "numpy": np.__version__,
            "splits": {name: list(seeds) for name, seeds in splits.items()},
            "previous_offline_test": list(PREVIOUS_TEST),
            "anisotropy": {"scales": SCALES.tolist(), "order": ["along_Y", "across_X"], "axes": AXES.tolist()},
            "cases": {"layouts": list(LAYOUTS), "kinds": KINDS, "levels": LEVELS, "motions": MOTIONS},
            "horizon_intervals": list(HORIZONS), "missing_time_groups": {d: [d] for d in GROUPS},
            "coverage_levels": [c / 100 for c in COVERAGES], "operating_point": .90,
            "min_cal_blocks": MIN_BLOCKS, "goal_cal_blocks": GOAL_BLOCKS, "origin_selection_salt": ORIGIN_SALT,
            "selection_protocol": "One uniform origin per seed and available exact d, ordered by case then tick.",
            "calibration_scope": "Main actor center, maximum score across the nine instants of each interval.",
            "offline_weighting": "Every selected seed/d/h record has equal weight; not the mix of planner queries.",
            "outage": "Original random mask, exact observed time_missing. Unsupported d outside 0..9 is rejected.",
            "interval_duration_s": DT, "sample_offsets_s": (TICK_SAMPLES * DT).tolist(), "limit_s": LIMIT * DT,
            "collision_samples": len(ACTUAL_SAMPLES), "recheck_samples": 503, "finite_order_statistic": "ceil((n+1)*c)",
            "bootstrap": {"seed": BOOTSTRAP_SALT, "replicates": N_RESAMPLES, "unit": "seed block", "ci": .95},
            "baselines": {m: asdict(mode) for m, mode in BASELINES.items()},
            "baseline_hypothesis_selection": {"confidence": DEFAULT_PROBABILITY, "threshold": COVERAGE},
            "geometry": {"center": "Ellipses centered on CV, or enclosure boxes expanded by q times the fixed scales.",
                         "planner": "Outer ellipse for a disc sum via a support-function bound. The padded oriented "
                                    "tractor box is checked against this ellipse in normalized coordinates. Multi-"
                                    "hypothesis enclosures use the fixed axes and are expanded once by q times scales.",
                         "logged_widths": "Mean projected full widths along Y and X over the nine interval instants.",
                         "secondary": "Original heuristic footprint, including scale .49 for all configurations."},
            "matched_coverage_selection": "Round pooled baseline Enclosure calibration coverage to the nearest "
                                          "whole percent, ties upward. Freeze before evaluation. Offline only.",
            "planned_configs": [config_fields(*config) for config in CONFIGS],
            "completed_planner_configs": [], "commands": [], "stages": {s: {"status": "pending"} for s in STAGES}}


def map_blocks(worker, seeds, workers, label):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, output in enumerate(pool.map(worker, seeds, chunksize=1), start=1):
            if n == 1 or n % 32 == 0 or n == len(seeds):
                print(f"{label}: {n}/{len(seeds)} seed blocks", flush=True)
            yield output


def calibrate(out, manifest, audit, workers):
    from conformal_checks import smoke

    audit["smoke"] = smoke()
    pilot_rows = [row for block in map_blocks(calibration_block, PILOT, workers, "Pilot") for row in block]
    pilot_quantiles = quantile_rows(pilot_rows, min_blocks=1)
    support = {r["d_group"]: r["n_cal_blocks"] for r in pilot_quantiles if r["h"] == 1}
    pilot_profiles = {config: profile for config, profile in load_profiles(pilot_quantiles).items() if config[1] == 60}
    assert len(pilot_profiles) == len(CP_METHODS)
    smoke_trials, smoke_errors = [], []
    for ep in cases(PILOT.start):
        rows, errors = planner_case(ep, perception(ep), pilot_profiles, check_arrivals=True)
        smoke_trials.extend(rows)
        smoke_errors.extend(errors)
    audit["smoke"].update({"pilot_support_by_exact_d": support, "planner_trials": smoke_trials,
                           "shared_observations_forecasts_and_truth_unchanged": True,
                           "max_recheck_gap_difference_m": max(smoke_errors)})
    write_json(out / "audit.json", audit)
    records = [row for block in map_blocks(calibration_block, CALIBRATION, workers, "Calibration") for row in block]
    rows_by_config([dict(r, target_coverage=None) for r in records], ORIGIN_FIELDS, [(m, None) for m in CP_METHODS])
    match_rows = [r for r in records if r["method"] == ENCLOSURE]
    n_covered = sum(r["baseline_enclosure_covered"] for r in match_rows)
    n_total = len(match_rows)
    matched_percent = (200 * n_covered + n_total) // (2 * n_total)
    assert 0 < matched_percent < 100
    selection = {"target_percent": matched_percent, "baseline_empirical_coverage": n_covered / n_total,
                 "baseline_n_covered": n_covered, "baseline_n_records": n_total, "selection_split": "calibration"}
    manifest["matched_coverage"] = selection
    manifest["planned_offline_configs"] = [config_fields(*config) for config in
                                           [*((m, None) for m in BASELINES), *cp_configs(matched_percent)]]
    quantiles = quantile_rows(records, MIN_BLOCKS, matched_percent)
    write_csv(out / "calibration_scores.csv.gz", records)
    write_csv(out / "quantiles.csv", quantiles)
    manifest["quantiles_sha256"] = digest(out / "quantiles.csv")
    nblocks = [r["n_cal_blocks"] for r in quantiles]
    audit["calibration"] = {"n_records": len(records), "matched_coverage_selection": selection,
                            "min_blocks_per_cell": min(nblocks),
                            "max_blocks_per_cell": max(nblocks), "matching_origins": True,
                            "unique_seed_per_method_d_h": True, "quantile_rank_and_monotonicity": True,
                            "missing_quantile_cells": [r for r in quantiles if not r["supported"]],
                            "cells_below_goal": sum(r["n_cal_blocks"] < GOAL_BLOCKS for r in quantiles)}


def evaluate(out, manifest, audit, workers):
    profiles = frozen_profiles(out, manifest)
    records = [row for block in map_blocks(partial(prediction_block, profiles=profiles), TEST, workers, "Offline test")
               for row in block]
    grouped = rows_by_config(records, ORIGIN_FIELDS, [*((m, None) for m in BASELINES), *profiles])
    assert {r["seed"] for r in records} == set(TEST)
    summary = coverage_summaries(grouped)
    write_csv(out / "prediction_eval.csv.gz", records)
    write_csv(out / "coverage_summary.csv", summary)
    comparison(out, summary)
    matched_coverage(out, grouped, manifest["matched_coverage"])
    audit["offline"] = {"n_records": len(records), "matching_origins_and_h": True,
                        "configs": [config_fields(*config) for config in grouped_configs(grouped)],
                        "frozen_profile_unchanged": digest(out / "quantiles.csv") == manifest["quantiles_sha256"]}
    assert audit["offline"]["frozen_profile_unchanged"]


def grouped_configs(grouped):
    return [(m, int(round(100 * c)) if c is not None else None) for m, c in grouped]


def simulate(out, manifest, audit, workers):
    profiles = {key: profile for key, profile in frozen_profiles(out, manifest).items() if key in CONFIGS}
    records, rechecks = [], []
    audit["planner"] = {"n_trials": 0, "completed_seed_blocks": [], "rechecked_cp_failures": 0}
    with (out / "planner_trials.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        worker = partial(planner_block, profiles=profiles)
        for seed, (rows, errors) in zip(PLANNER, map_blocks(worker, PLANNER, workers, "Planner test"), strict=True):
            writer.writerows(rows)
            file.flush()
            records.extend(rows)
            rechecks.extend(errors)
            audit["planner"]["completed_seed_blocks"].append(seed)
            audit["planner"]["n_trials"] = len(records)
            audit["planner"]["rechecked_cp_failures"] = len(rechecks)
    grouped = rows_by_config(records, CASE_FIELDS, [*((m, None) for m in BASELINES), *profiles])
    summary = planner_summaries(grouped)
    write_csv(out / "planner_summary.csv", summary)
    with (out / "coverage_summary.csv").open(newline="") as file:
        comparison(out, csv.DictReader(file), summary)
    audit["planner"].update({"matching_cases": True, "status_counts_and_failure_cost": True,
                             "max_recheck_gap_difference_m": max(rechecks, default=None)})
    manifest["completed_planner_configs"] = [config_fields(*config) for config in grouped_configs(grouped)]


def run(args):
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    stages = STAGES if args.stage == "all" else (args.stage,)
    out = OUT / args.run_id
    if out.resolve() != out or not out.resolve().is_relative_to(OUT):
        raise ValueError("The run must stay inside the project's Data/Conformal directory")
    manifest_path, audit_path = out / "manifest.json", out / "audit.json"
    if stages[0] == "calibrate":
        out.mkdir(parents=True, exist_ok=False)
        independent = [set(r) for r in (*LEGACY_RANGES, PILOT, CALIBRATION, PREVIOUS_TEST, TEST)]
        assert len(set.union(*independent)) == sum(map(len, independent))
        assert PLANNER == TEST[:len(PLANNER)]
        manifest = run_metadata()
        audit = {"seed_splits_disjoint_from_each_other_and_legacy": True,
                 "new_test_disjoint_from_previous_cp_splits": True,
                 "planner_is_offline_test_prefix": True, "deviations": [],
                 "unsupported_missing_time": "Reject; no fallback lookup."}
    else:
        manifest = json.loads(manifest_path.read_text())
        audit = json.loads(audit_path.read_text())
        assert manifest["source_sha256"] == source_hashes(), "Run and current source hashes differ"
    manifest["commands"].append({"argv": [sys.executable, *sys.argv], "workers": args.workers})
    entries = dict(zip(STAGES, (calibrate, evaluate, simulate), strict=True))
    for stage in stages:
        prior = STAGES[:STAGES.index(stage)]
        if manifest["stages"][stage]["status"] != "pending" or any(
                manifest["stages"][s]["status"] != "complete" for s in prior):
            raise ValueError(f"Stage {stage} requires a pending status and completed preceding stages")
        state = manifest["stages"][stage] = {"status": "running", "workers": args.workers}
        write_json(manifest_path, manifest)
        start = perf_counter()
        try:
            entries[stage](out, manifest, audit, args.workers)
            state["status"] = "complete"
        except BaseException as exc:
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            state["runtime_s"] = perf_counter() - start
            write_json(manifest_path, manifest)
            write_json(audit_path, audit)
    print(out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-id", required=True, help="New run directory name under Data/Conformal")
    cli.add_argument("--stage", choices=("all", *STAGES), default="all")
    cli.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = cli.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run_id) or args.workers < 1:
        cli.error("Valid run ID and positive worker count required")
    run(args)
