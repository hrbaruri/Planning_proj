# Fixed-route pedestrian stress benchmark

The robot follows the original straight inspection route at the original speed and acceleration limits. Pedestrians cross at 0 m, −2.9 m and 2.7 m along the route. The single-pedestrian control contains only the pedestrian at 0 m. The three-pedestrian condition adds the two other walkers to the same scene.

## Reproduce the benchmark

Run from the project folder. Results here used Python 3.14.7, NumPy 2.5.3 and Matplotlib 3.11.2. The benchmark imports the existing code and uses the frozen pedestrian settings and learned table in `Data/Summary.json` and `Data/RL_Policy.json`.

```powershell
python -B Code/pedestrian_stress.py --first-seed 92000 --seeds 96 --workers 4
python -B Code/plot_pedestrian_stress.py
```

Use `--workers 1` for a serial run where process creation is restricted. Add `--out` to both commands to put results in a different directory.

## Experiment design

- The pilot used seeds 91000–91007. The main run uses fresh seeds 92000–92095. The return behavior was added during development to test a specific failure mode. Its frequency in this stress benchmark has no real-world interpretation.
- Each seed supplies one or three pedestrians, three behavior profiles and two sensing conditions. All 14 original methods face the same scenarios. This yields 96 episodes per method and condition. The visible condition still includes noisy readings.
- Pedestrians walk continuously, pause near the route and resume, or cross and then turn back. In pause cases the central pedestrian always pauses and each added pedestrian has a 75% chance to pause. In return cases all walkers turn back. Crossing times vary around the robot's estimated unimpeded traversal schedule.
- Dropouts are per pedestrian and scripted around their encounter. A matched visible episode has identical ground-truth positions and noise draws. Track identities and crossing stations are supplied to the controller. No pedestrian association logic or physical occlusion model is used.
- Each candidate robot trajectory must pass the original geometry and release checks for every pedestrian. The stop-line controller applies the lowest requested speed. The frozen RL policy is evaluated in each pedestrian's local crossing coordinates and the strictest active speed request wins. The policy has no coordination state and receives no retraining.
- The simulator checks physical clearance at 201 samples per control interval and terminates on first contact, arrival or the 28 s time limit. Close arrivals use the original 0.40 m threshold. Capped traversal time charges 28 s for collisions and timeouts. The reported contact interval ends at the recorded episode time.
- On 252 single-pedestrian replays of the original standard, long-dropout and intermittent profiles, the adapter reproduced the original controller trajectories and terminal outcomes. Minimum clearance agreed within 5 mm.

## Outputs

| File | Contents |
|---|---|
| Trial_Metrics.csv | One row per method, scenario and seed, including the first contact's crossing location and last detection age |
| Summary.json | Contacts, arrivals, timeouts, clearance and capped traversal time grouped by condition |
| Contact_Replays.json.gz | Robot position and speed history for contact episodes. The seed and condition regenerate the pedestrian paths and observations. |
| Contact_Rates.png | Contact counts for the observation-based release controller in all 12 conditions |
| Matched_Replay.png | Space-time plot of one stress case under both sensing conditions |

The current planner scores progress over 3.5 s of already time-indexed acceleration trajectories and checks a further 1.25 s of braking. The tracker assumes forward pedestrian motion in its predictions, including after a turn. A return during a dropout can therefore invalidate a release that relied on the earlier crossing. The stress benchmark measures that failure without changing the estimator or planning algorithm.

## Main run findings

The main run produced 16,128 trials. The table shows episodes with contact for the observation-based release controller. Every cell contains 96 matched seeds.

| Pedestrian behavior | One, visible | Three, visible | One, dropout | Three, dropout |
|---|---:|---:|---:|---:|
| Continuous walk | 0 | 0 | 0 | 0 |
| Pause and resume | 5 | 1 | 3 | 0 |
| Cross and turn back | 29 | 51 | 48 | 81 |

With three pedestrians returning during dropouts, the fixed-margin controller had 88 contacts, the previous combined planner had 84 and the RL-assisted observation-based controller had 79. All 81 observation-based contacts occurred while the contact pedestrian was missing, and 80 retained a clearance decision from the first crossing. Of these 81 contacts, 61 occurred at the first station, 17 at the central station and three at the final station. In 33 matched seeds the visible run arrived and the dropout run collided. In three seeds the outcomes went in the other direction.

The increase is specific to the return stressor. Added pedestrians sometimes slowed the robot enough to avoid contacts in the pause condition. In the three-pedestrian hidden-return condition, the large share of first-station contacts points toward testing prediction and release rules before attributing failures to coordination across crossings. To measure a longer planning horizon's value separately, compare how well the controller times two successive crossings when the occupancy windows are predictable.

The plotted replay shows seed 92036. The robot arrives in the visible version and contacts a returning pedestrian at the last station during a dropout. The example was selected to illustrate a downstream failure.
