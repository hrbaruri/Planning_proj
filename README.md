# Inspection robot motion planning

## Revised 2D study for the report

Wen shared `Rover_Code_Revised.zip` in the team Telegram chat alongside
`Final_Report 2.docx` after Matthew's review. The archive's original folder,
[`MA030420_Rover_Code/`](MA030420_Rover_Code/README.md), contains the two maps,
the planner, the recorded runs for sets A–C, and the figures for the revised report.

Run the checks from that folder with Python 3.12 and the listed dependencies.

```sh
cd MA030420_Rover_Code
python -m pip install -r requirements.txt
python Code/results.py --check
python Code/verify.py
python Code/check_replays.py
```

## Fixed-route pedestrian stress test

The original [Code](Code/) and [Data](Data/) directories at the repository root
contain the straight-route study. Follow the [stress test instructions](Data/Pedestrian_Stress/README.md)
from the repository root to compare one and three pedestrians, including pedestrians
who turn back.

Keep the results separate. The fixed-route study uses a 0.25 s control step and a
28 s time limit. The 2D study uses a 1 s step and a 44 s time limit.
