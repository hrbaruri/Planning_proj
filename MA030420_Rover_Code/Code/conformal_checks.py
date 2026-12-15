"""Smoke assertions for conformal geometry and the unchanged baseline rollouts."""

import gzip
import json

import numpy as np

from conformal import (AXES, BASELINES, ENCLOSURE, PADDING, SCALES, SINGLE, baseline_region, cp_scores,
                       missing_group, outer_ellipse, planning_region, quantile, rectangle_score)
from model import FORECAST_TIMES, PED_RADIUS, RADIUS, TRACTOR, Footprint, Perception, episode, perception
from planner import enclosure, fits
from study import DEFAULT_PROBABILITY, HERE, job


def geometry():
    shape = FORECAST_TIMES.shape + (2,)
    assert shape == (8, 9, 2)
    assert np.array_equal(FORECAST_TIMES[[0, -1]][:, [0, -1]], [[0., 1.], [7., 8.]])
    low, high = np.array([7., 4.]), np.array([7., 7.])
    points = np.array([[7., 5.5], [7.4, 6.], [7., 8.5], [7.8, 12.]])
    local_low, local_high, local_points = low @ AXES.T, high @ AXES.T, points @ AXES.T
    scores = rectangle_score(local_low, local_high, local_points, SCALES)
    np.testing.assert_allclose(scores, [0., .4, 1.5 / 8, .8])
    q = .6
    expansion = q * SCALES
    inside = ((local_points >= local_low - expansion) & (local_points <= local_high + expansion)).all(axis=-1)
    np.testing.assert_array_equal(inside, scores <= q)
    assert quantile(list(range(1, 101)), 90) == (91, 91.)
    assert quantile([0.], 95) == (2, None)
    assert (missing_group(0), missing_group(9)) == (0, 9)
    try:
        missing_group(10)
    except ValueError:
        pass
    else:
        raise AssertionError("Unsupported d=10 must be rejected")

    turn = np.array([[.6, -.8], [.8, .6]])
    truth = np.broadcast_to(points[0], shape).copy()
    truth[0, 0], truth[-1, -1] = points[1], points[2]
    radii = np.linspace(0., .8, 8)
    angles = np.linspace(0., 2 * np.pi, 201)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    for radius in (RADIUS, PED_RADIUS + RADIUS + PADDING):
        disk_sum_support = np.linalg.norm(radii[:, None, None] * SCALES * directions, axis=-1) + radius
        ellipse_support = np.linalg.norm(outer_ellipse(radii, radius)[:, None, :] * directions, axis=-1)
        assert (ellipse_support + 1e-12 >= disk_sum_support).all()
        np.testing.assert_allclose(outer_ellipse(radii, radius)[0], [radius, radius])
    for kind in ("pedestrian", "tractor"):
        main = Footprint(np.broadcast_to(low, shape), np.eye(2), np.zeros(shape), kind)
        alternate = Footprint(np.broadcast_to(high, shape), turn, np.zeros(shape), kind)
        multi = Perception(True, True, 0, main, None, main, alternate)
        single = Perception(True, True, 0, main, None, main, None)
        scores = cp_scores(multi, truth)
        assert scores[ENCLOSURE].shape == "box" and scores[ENCLOSURE].n_hypotheses == 2
        np.testing.assert_allclose(scores[ENCLOSURE].interval, [.4, 0., 0., 0., 0., 0., 0., 1.5 / 8])
        np.testing.assert_allclose(scores[SINGLE].interval[1:], [1.5 / 8] * 6 + [4.5 / 8])
        widths, area = scores[ENCLOSURE].dimensions_and_area(np.full(8, q))
        np.testing.assert_allclose(widths, np.broadcast_to([3. + 16 * q, 2 * q], (8, 2)))
        np.testing.assert_allclose(area, (3. + 16 * q) * 2 * q)
        widths, area = scores[SINGLE].dimensions_and_area(np.full(8, q))
        np.testing.assert_allclose(widths, np.broadcast_to([16 * q, 2 * q], (8, 2)))
        np.testing.assert_allclose(area, np.pi * 8 * q**2)

        # Changing footprint heading cannot rotate the CP frame.
        rotated_main = Footprint(main.center, turn, main.uncertainty, kind)
        rotated = Perception(True, True, 0, rotated_main, None, rotated_main, alternate)
        for method, result in cp_scores(rotated, truth).items():
            np.testing.assert_array_equal(result.interval, scores[method].interval)

        center, axes, halves, shape_name = planning_region(multi, ENCLOSURE, radii)
        original_center, _, original_halves, tractor = enclosure(multi, scale=0., axes=AXES)
        np.testing.assert_array_equal(center, original_center)
        np.testing.assert_array_equal(axes, AXES)
        np.testing.assert_allclose(halves - original_halves, np.broadcast_to(radii[:, None, None] * SCALES, shape))
        assert tractor == (kind == "tractor") and shape_name == ("tractor" if tractor else "box")

        assert cp_scores(single, truth)[ENCLOSURE].shape == "ellipse"
        single_region = planning_region(single, SINGLE, radii)
        for a, b in zip(planning_region(single, ENCLOSURE, radii), single_region, strict=True):
            np.testing.assert_array_equal(a, b)
        half = single_region[2]
        if tractor:
            np.testing.assert_allclose(half, np.broadcast_to(TRACTOR + PADDING, shape))
            ellipse_map = single_region[4]
            # At q=0, the transformed check agrees with the existing rounded
            # box check for a rotated tractor, including points near corners.
            rng = np.random.default_rng(770421)
            probes = main.center[0] + rng.uniform(-3., 3., (100, 9, 2))
            np.testing.assert_array_equal(fits(probes, main.center[0], turn, half[0], "tractor"),
                                          fits(probes, main.center[0], turn, half[0], "tractor_ellipse",
                                               ellipse_map[0]))
            # In the axis-aligned case, test both unequal support lengths.
            axes_xy = outer_ellipse(radii, RADIUS)[-1, ::-1]
            boundary = (half[-1] + axes_xy) * np.eye(2)[:, None, :]
            for factor, expected in ((.999, False), (1.001, True)):
                probes = main.center[-1] + factor * boundary
                np.testing.assert_array_equal(fits(probes, main.center[-1], main.axes, half[-1],
                                                   "tractor_ellipse", ellipse_map[-1]), [expected, expected])
        else:
            np.testing.assert_array_equal(single_region[1], AXES)
            expected = outer_ellipse(radii, PED_RADIUS + RADIUS + PADDING)[:, None, :]
            np.testing.assert_allclose(half, np.broadcast_to(expected, shape))
        inside, area, n, region, widths = baseline_region(single, main.center, "baseline_cv")
        assert n == 1 and region == ("box" if tractor else "ellipse")
        assert inside.all() and (area == 0.).all() and (widths == 0.).all()
        assert not baseline_region(single, truth, "baseline_cv")[0].any()

    # Real views exercise stopping and restart forecast activation.
    views = perception(episode("open_center", "pedestrian", "stress", 100000, "stops"))
    assert any(v.time_missing > 0 and v.stopping is not None for v in views)
    assert any(v.time_missing == 0 and v.resume is not None for v in views)


def baseline_regression():
    with gzip.open(HERE / "Data" / "FinalCheck" / "Raw.json.gz", "rt") as file:
        saved = json.load(file)
    old_names = {"forecast_2d": BASELINES["baseline_cv"], "envelope_2d": BASELINES["baseline_enclosure"]}
    count = 0
    max_gap_delta = 0.
    for old_case, old_rows in saved["cases"]:
        if old_case["seed"] != saved["split"]["test"]:
            continue
        key = [old_case[k] for k in ("layout", "kind", "level", "seed", "motion")]
        case, rows = job((*key, old_names, DEFAULT_PROBABILITY, None, False, True))
        assert case == old_case
        for method, row in rows.items():
            old = old_rows[method]
            assert {k: v for k, v in row.items() if k != "gap_m"} == {
                k: v for k, v in old.items() if k != "gap_m"}
            delta = abs(row["gap_m"] - old["gap_m"])
            assert delta < 1e-12
            max_gap_delta = max(max_gap_delta, delta)
            count += 1
    assert count == 32
    return {"seed": saved["split"]["test"], "n_trials": count, "max_gap_difference_m": max_gap_delta,
            "actions_states_outcomes_and_other_metrics_exact": True}


def smoke():
    geometry()
    return {"geometry_and_quantile_assertions": True, "baseline_regression": baseline_regression()}
