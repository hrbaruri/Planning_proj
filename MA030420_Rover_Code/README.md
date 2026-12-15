# Motion Planning with Uncertainty at Blind Intersections: A Comparative Study

MA030420 Planning Algorithms in Artificial Intelligence, Skoltech

Andy Zubov, Majd Ibrahim, Matthew Iskornev, Hritendu Russo Baruri, Wen Jiang

## Code and experiments

How do uncertainty-aware planning strategies affect safety and efficiency when a robot temporarily loses track of another road user? We compare five main 2D planners, then test individual design changes and learned speed requests. The open layout supports straight and turning routes. In the blocked layout, the robot must turn around a fixed obstacle.

### Quick start

Use Python 3.12. Run these commands from the extracted directory that contains this README.

    python -m pip install -r requirements.txt
    python Code/results.py --check
    python Code/verify.py
    python Code/check_replays.py

The first check compares the two CSV summaries with the three sets of simulation results. The second checks all 14,080 recorded controller trajectories. The third checks the data behind Figures 2 and 3, including all 15,360 replay records, the original set C points and the filter diagnostics. These commands leave the packaged results unchanged.

- **Code/** contains the simulation, planner, training procedure and analysis scripts.
- **Data/Controller_Summary.csv** reports the results by controller and test set.
- **Data/Paired_Comparisons.csv** gives differences for matched runs, with confidence intervals.
- **Figures/** contains the maps, comparison plots and individual cases. The report uses Layouts.png (Fig. 1), Safety_Efficiency.png (Fig. 2), Outage_Duration.png (Fig. 3) and Braking.png (Fig. 4). The two new plots also have vector PDF copies.
- **Data/Outage/** contains the duration experiment. Summary.csv gives one row per method and duration. Trials.csv contains every result. Outage in seconds equals first_visible minus first_hidden. Trajectories.json.gz stores duration, scenario key, controller states and actions. Audit.json records the independent geometry check.
- **Data/Learning_Audit.csv** and **Data/Filter_Diagnostics.csv** contain training counts and validation errors.

## Detection outages and the safety–efficiency comparison

Figure 2 compares the five main planners on the original 512 cases of set C. Full enclosure and early stop both had zero contacts. Mean capped times were 27.49 and 27.86 s, respectively. Their difference also reflects different release and prediction rules. Both planners could turn.

For Figure 3 we replay each of the 512 cases at 1, 3, 5, 7, 9 and 11 s with the same five frozen controllers. The original outage draw determines the physical restart time. Only the observation mask changes. The test reuses scenes, so the 15,360 controller runs do not constitute independent new scenarios. At the 1,480 matching durations and method combinations, the replayed histories agree exactly with the corresponding records from C. There were two timeouts at 5 s, one for each of separate forecasts and full enclosure.

To reproduce the figures and the diagnostics, run these commands after generating sets A–C, or use the included data. Each command except the last writes its own output files.

    python Code/filter_diagnostics.py
    python Code/learning_audit.py --workers 2
    python Code/outage_study.py --workers 4
    python Code/report_figures.py
    python Code/check_replays.py

To regenerate the two plots alone, use the fourth command. The new figures use the measured results in Data/Controller_Summary.csv and Data/Outage/Summary.csv.

### Tracking and speed requests

The filter processes x and y independently at 1 Hz. Each axis uses position and velocity, with a constant-velocity transition and process noise Q = σ² uuᵀ where u = (0.5, 1)ᵀ. The acceleration standard deviations are 0.12 and 0.24 m/s². Position noise standard deviations for the intermittently seen actor are (0.09, 0.12) m in standard trials and (0.18, 0.24) m in stress trials. The other pedestrian uses (0.08, 0.10) and (0.13, 0.18) m respectively. The stress generator multiplies all assumed standard deviations for observations by 1.32. These are simulated sensor settings.

The auxiliary learning experiment fits an empirical transition model in the crossing region. Exploration requests the normal plan, no cruise or a stop/hold with probabilities 0.56, 0.28 and 0.16. We retain state–request pairs with at least five samples. The step reward is −1 + 0.14 Δd − 3.5 max(0, 0.40 − g) + b. Here Δd is the reduction in static moves to the goal, g is the minimum physical clearance in metres and b equals −60 on contact, +3 on arrival, −18 on timeout and zero otherwise.

Value iteration uses discount 0.95 and a stopping tolerance of 0.00001 on the largest absolute update. Only 2D confirmation reached this tolerance, after 141 sweeps. Straight-line confirmation and 2D full enclosure reached the cap of 160 sweeps. The audit compares all policy entries with the saved policies before writing the CSV.

## What changed when the robot braked earlier?

The original confirmation rule could engage when the robot was already too close to the line to stop. At 0.90 m/s, it travels another 0.45 m while braking. The early-stop rule checks whether it can still stop at the line after the next move. Before release, the robot must be stationary at x = 5.85 or 6.30 m and have a confirmed track.

| Set | Cases per 2D method | Base seeds | Crossings before confirmation, original → early stop | Contacts, original → early stop |
| --- | ---: | --- | ---: | ---: |
| A · Initial | 256 | 49300–49315 | 10 → 0 | 3 → 0 |
| B · Replication | 512 | 60100–60131 | 8 → 0 | 2 → 1 |
| C · Fresh test | 512 | 83100–83131 | 6 → 0 | 3 → 0 |

We used A and B to investigate failures. We fixed the revised rule before running C. In C, the mean penalty for the early stop was 0.508 s per trial, with a paired 95% bootstrap interval of 0.39 to 0.60 s. In B, pedestrian case 60121 ended in contact after the sensor recovered. Reserving braking distance still leaves uncertainty about when it is safe to go again.

## Finding a specific run

Set A is in **Data/**, set B in **Data/Replication/** and set C in **Data/FinalCheck/**. Each directory includes a row per controller run in **Trials.csv**, complete recorded states, observations and policies in **Raw.json.gz**, and audited statistics in **Summary.json**. Match runs on layout, actor kind, difficulty, seed and motion. Each pair shares all of these fields except motion.

- To reproduce the braking example, filter A to open_center, pedestrian, stress, seed 49308, stops. With wait_2d the first contact is about 8.40 s. With envelope_2d it is 13.06 s. With approach_2d the robot arrives at 28 s. The CSV records the end of the command interval. **Data/Failure_Replay.json** gives the finer samples for the enclosure failure.
- **Figures/Replay.png** shows a different case, 49307. **Figures/Braking.png** compares the approaches in 49308. **Data/Lattice_Example.json** gives the 78 reachable positions and recorded route for the lattice example.
- Validation used 64 cases from seeds 41000–41003. Training used 192 cases from seeds 43000–43011, including 96 open-map cases. Nine 2D methods run on both maps. Four straight-route methods run on the open map. Across the three test sets there are 1,280 scenarios and 14,080 controller runs.

### Controller names

| Method | Decision rule |
| --- | --- |
| forecast_2d, forecast_line | Continue the filtered motion forecast |
| wait_2d, wait_line | Require two consecutive detections after track loss |
| approach_2d, approach_line | Add stopping distance and a mandatory rest before release |
| both_2d | Check the two projected footprints separately |
| restart_2d | Add a possible restart to the separate checks |
| boxed_2d | Enclose the footprints in a common rectangle without a restart forecast |
| envelope_2d | Use the common rectangle and the restart forecast |
| wait_rl, wait_line_rl, envelope_rl | Add learned speed requests to the corresponding planner |

### Reading the numbers

A contact occurs when simulated bodies touch or overlap. A close arrival reaches the goal with a minimum gap under 0.40 m. An occupied entry means that the robot center entered the marked zone while the tracked actor overlapped it. The two bodies can still be apart. An unconfirmed passage counts a trial in which the robot crossed the hold line while the track lacked confirmation. The summary leaves this field blank for controllers without a confirmation rule.

Mean capped time charges a failure 44 s. Mean waiting time covers stationary holds on successful runs and excludes turns. In the paired table, a difference is the first method minus the second. For example, approach_vs_wait compares early stop with confirmation in 2D. The intervals use 5,000 resamples of entire seed blocks. The last column uses only cases in which both methods arrived.

Forecast weights of 0.60 and 0.40 describe continued motion and braking. The benchmark includes both branches equally often. The counts apply to these simulated cases.

## Additional checks

Keep Python assertions enabled. To regenerate all three experiments in temporary directories, compare them with the stored data and repeat the checks, run the following.

    python Code/verify.py --rerun --workers 4

The verifier checks seed separation, matched observations and decisions, trajectories, crossing entries, CSV records and summary statistics. It rechecks clearance at 503 instants per control interval. Sampling can still miss a very short event.

For a small trial that writes only to the smoke directory, run the following.

    python Code/study.py --smoke --workers 2 --test-start 45000 --out smoke/data
    python Code/analyze.py --input smoke/data/Raw.json.gz --out smoke/data --figures smoke/figures --stats-only

## Rebuild the data and figures

These commands replace the generated data and plots. The standard workflow uses only the Python packages in requirements.txt.

    python Code/study.py --workers 4
    python Code/analyze.py
    python Code/study.py --test-start 60100 --test-seeds 32 --workers 4 --out Data/Replication
    python Code/analyze.py --input Data/Replication/Raw.json.gz --out Data/Replication --stats-only
    python Code/study.py --test-start 83100 --test-seeds 32 --workers 4 --out Data/FinalCheck
    python Code/analyze.py --input Data/FinalCheck/Raw.json.gz --out Data/FinalCheck --stats-only
    python Code/results.py
    python Code/lattice_example.py
    python Code/replay_failure.py
    python Code/case_study.py

To render the optional video of case 49308, install FFmpeg with libx264 support and run the command below. It creates **Figures/Crossing_Replay.mp4**.

    python Code/case_study.py --movie

Model assumptions and sensor simulation are in Code/model.py. Code/planner.py implements the state lattice and finite-horizon search. Code/study.py runs the comparisons and trains the speed policies. Code/analyze.py computes the paired comparisons and audits path geometry.
