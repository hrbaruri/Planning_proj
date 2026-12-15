# RL Component Review and Results

Project: *Motion Planning with Uncertainty at Blind Intersections* (Planning Algorithms in AI).
Reviewer comment addressed: "The RL component is described sparsely. No reward formula, exploration method, number of training iterations, etc. Maybe we should abandon it?"

Note: `study.py` and `analyze.py` were not available during the review, so RL was checked against the report, `learning_audit.py` and the output below.

---

## 1. Code and report vs. proposal

| Proposal item | Status |
|---|---|
| Paired scenarios (actor keeps moving vs. stops and restarts; same outage and noise) | Done. `episode()` fixes everything within a pair, and `outage_study.py` asserts identical trajectories |
| Forecast-based vs. confirmation-based release | Done |
| Confirmation controller with and without RL | Done (Sec. V-D) |
| Pedestrian or tractor, varied outage timing and duration | Done, plus a controlled 1-11 s outage sweep |
| Metrics: occupied entry, contacts, clearance, wait, traversal time | Done (clearance reported as close arrivals and p10 gap) |
| Held-out evaluation | Done (train, validation, three test sets) |

Scope changes relative to the proposal:
- The proposal described a straight route. The report uses a 2D lattice with turns, and keeps the straight-route comparison.
- Three additional planners were added (separate forecasts, enclosure, early stop), plus a second visible pedestrian.

Open research issue: in the 1 s outage replays, early stop and enclosure still collide after tracking resumes, because the restart forecast expires. The report states this honestly.

---

## 2. RL status vs. the reviewer's comment

| Requested | Now in the report |
|---|---|
| Reward formula | `r = -1 + 0.14*Δd - 3.5*max(0, 0.40 - g) + b`; b = -60 contact, +3 arrival, -18 timeout |
| Exploration method | Fixed random behavior policy, request probabilities 0.56 / 0.28 / 0.16 (not called exploration in the text) |
| Training amount | 96 (straight-line) or 192 (2D) runs; 524 / 684 / 699 transitions; γ = 0.95; 160-sweep cap |
| Reproducibility | `learning_audit.py` retrains and checks the policies match the recorded ones |

The method is model-based: estimate transition probabilities and mean rewards from logs (at least 5 samples per state-request), then run value iteration. It is not online RL.

---

## 3. Convergence diagnostic

Script: `rl_convergence.py` (retrains each policy, records max value change per sweep).

Last 10 residuals:

| Planner | Final residuals (last of 10) | Trend |
|---|---|---|
| wait_line_rl | 2.93e-05 to 1.55e-05 | smooth decay |
| wait_rl | 2.08e-05 to 9.83e-06 | smooth decay |
| envelope_rl | 3.92e-04 to 2.47e-04 | smooth decay |

Consecutive-residual ratios are about 0.93 to 0.95, roughly γ = 0.95. This is ordinary geometric contraction, not oscillation or cycling. The earlier suspicion about the -3 unseen-successor value was wrong.

Remaining value error bound is residual × γ/(1-γ), about 19 × residual:

| Planner | Sweeps | Final max change | Value error bound |
|---|---|---|---|
| wait_rl | 141 (converged) | 9.8e-6 | under 2e-4 |
| wait_line_rl | 160 (cap) | 1.55e-5 | about 3e-4 |
| envelope_rl | 160 (cap) | 2.5e-4 | about 5e-3 |

To close it fully: raise the cap to about 300 (find it with `grep -n "160" study.py`) and check the policy is unchanged. Envelope needs about 60 more sweeps to reach 1e-5. If a few states change, report how many.

---

## 4. RL results (candidate Table II)

Cells are contacts / close arrivals / mean capped time (s). Straight-route sets have 128 / 256 / 256 trials for A / B / C; 2D sets have 256 / 512 / 512.

| Planner | Set A | Set B | Set C |
|---|---|---|---|
| wait_line | 3 / 4 / 24.47 | 1 / 4 / 24.37 | 3 / 2 / 24.87 |
| wait_line_rl | 0 / 1 / 24.29 | 0 / 1 / 24.45 | 0 / 1 / 24.63 |
| wait_2d | 3 / 5 / 27.11 | 2 / 12 / 27.23 | 3 / 3 / 27.36 |
| wait_rl | 3 / 5 / 27.16 | 2 / 12 / 27.27 | 3 / 3 / 27.42 |
| envelope_2d | 1 / 4 / 27.43 | 0 / 5 / 27.58 | 0 / 3 / 27.49 |
| envelope_rl | 1 / 4 / 27.41 | 0 / 5 / 27.58 | 0 / 3 / 27.53 |

Findings:
- **Straight route:** RL removes all 7 contacts across A-C (3, 1, 3 to 0) and reduces close arrivals. Part of the capped-time drop comes from failures being charged 44 s. In set B the capped time rises by 0.08 s.
- **2D planners:** contacts and close arrivals are identical with and without RL. `wait_rl` is 0.04-0.06 s slower in every set. `envelope_rl` is within ±0.04 s.
- **Caveat:** 7 contacts to 0 is a small count. A paired bootstrap using the existing `analyze.py` pairing would strengthen it.

---

## 5. Other observations from the output

- `boxed_2d` and `restart_2d` are the single-change ablations. Set C: 1 and 6 contacts, matching the report text. Consider adding them to a table or appendix.
- `approach_line` has 0 contacts and 0 close arrivals in every set. Early stop alone matches what RL achieves on the straight route. Worth one sentence.

| Planner | A | B | C |
|---|---|---|---|
| approach_line | 0 / 0 / 25.05 | 0 / 0 / 25.25 | 0 / 0 / 25.43 |
| boxed_2d | 2 / 7 / 27.49 | 3 / 6 / 27.62 | 1 / 4 / 27.47 |
| restart_2d | 3 / 7 / 27.09 | 3 / 13 / 27.11 | 6 / 10 / 27.15 |

---

## 6. Suggested report text

**Sec. III-D (method):**

> Training data come from a fixed random behavior policy that issues speed requests with probabilities 0.56, 0.28 and 0.16, so exploration is uniform over a fixed distribution rather than adaptive (no ε-greedy). The method is model-based: we estimate transition probabilities and mean rewards from logged transitions and solve the resulting MDP by value iteration (γ = 0.95, cap 160 sweeps). Training data are 96 (straight-line) or 192 (2D) episodes. The policy is learned once and evaluated on held-out seeds.

**Sec. III-D (convergence):**

> Value iteration contracted geometrically at roughly the discount rate. The two runs that stopped at the 160-sweep cap had final maximum changes of 1.6e-5 and 2.5e-4, which bound the remaining value error by about 3e-4 and 5e-3.

**Sec. V-D (replace set-A-only numbers):**

> Across sets A-C, learned speed requests removed all seven line-confirmation contacts (3, 1, 3 to 0). For the 2D planners they left every contact and close-arrival count unchanged and changed capped time by -0.02 to +0.06 s.

**Limitations:**

> The learned policy is trained once with a single seed and a five-feature state; we report no variance across training runs. Two of the three value-iteration runs reached the sweep cap.

**Conclusion:**

> Learned speed requests helped only on the straight route. Once the planner could turn, they added nothing.

---

## 7. To-do checklist

- [ ] Raise the value-iteration cap to about 300 and confirm the policies are unchanged
- [ ] Add Table II (RL rows) to the report
- [ ] Add the exploration / model-based sentence to Sec. III-D
- [ ] Update Sec. V-D with the A-C numbers
- [ ] Add the single-seed limitation and the Conclusion sentence
- [ ] Optional: paired bootstrap for the 7 to 0 contact reduction
- [ ] Optional: retrain with about 5 training seeds and report the spread
- [ ] Optional: note that `approach_line` achieves 0 contacts without RL
- [ ] Confirm in `study.py` that the 0.60 / 0.40 forecast weights and 0.90 retention rule are implemented as described
