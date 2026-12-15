"""Reproduce the policies and report the observed value-iteration stopping counts."""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from study import HERE, Mode, batches, fit


def check(workers, out):
    with gzip.open(HERE / "Data" / "FinalCheck" / "Raw.json.gz", "rt") as file:
        recorded = json.load(file)
    names = ("wait_line_rl", "wait_rl", "envelope_rl")
    methods = {name: Mode(**{**recorded["methods"][name], "rl": False}) for name in names}
    start = recorded["split"]["train"]
    count = recorded["counts"]["train"] // 16
    with ProcessPoolExecutor(max_workers=workers) as pool:
        episodes = batches(pool, start, count, methods, training=True)
    stats = []
    for name in names:
        transitions = [step for _, outcomes in episodes for step in outcomes.get(name, [])]
        residuals = []
        policy = fit(transitions, residuals=residuals)
        serialized = [[list(k), v] for k, v in sorted(policy.items())]
        if len(transitions) != recorded["decisions"][name] or serialized != recorded["policy"][name]:
            raise RuntimeError(f"The reproduced policy differs from the original for {name}")
        row = dict(method=name, training_cases=sum(name in r for _, r in episodes),
                   transitions=len(transitions), states=len(policy), sweeps=len(residuals),
                   final_max_change=residuals[-1], policy_matches=True)
        print(row)
        stats.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=stats[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--out", type=Path, default=HERE / "Data" / "Learning_Audit.csv")
    args = cli.parse_args()
    check(args.workers, args.out)
