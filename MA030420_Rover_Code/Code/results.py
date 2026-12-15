"""Export the three audited JSON summaries as two rectangular CSV files."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "Data"
SPLITS = (("A", DATA), ("B", DATA / "Replication"), ("C", DATA / "FinalCheck"))


def summaries():
    controllers, comparisons = [], []
    for split, folder in SPLITS:
        s = json.loads((folder / "Summary.json").read_text(encoding="utf-8"))
        for method, row in s["all"].items():
            if row["n"] != row["contacts"] + row["timeouts"] + row["arrivals"]:
                raise ValueError(f"{split} {method} has inconsistent outcomes")
            rule = s["hold_line"].get(method, {})
            controllers.append({
                "set": split, "method": method,
                "trials": row["n"], "arrivals": row["arrivals"],
                "contacts": row["contacts"], "timeouts": row["timeouts"],
                "close_arrivals": row["near"], "trials_with_occupied_entry": row["occupied"],
                "trials_with_unconfirmed_passage": rule.get("unconfirmed_passages"),
                "contacts_in_those_trials": rule.get("contacts_in_those_trials"),
                **{k: row[k] for k in ("mean_capped_s", "mean_s_arrived", "mean_wait_s_arrived",
                                       "mean_path_m_arrived", "p10_gap_m", "detours")}
            })
        for group in ("paired", "time_by_map", "approach_vs_wait_by_map", "time_by_motion"):
            for name, a in s[group].items():
                test = {"time_by_map": "envelope_vs_wait",
                        "time_by_motion": "envelope_vs_wait",
                        "approach_vs_wait_by_map": "approach_vs_wait"}.get(group, name)
                comparisons.append({
                    "set": split, "contrast": test, "stratum": "all" if group == "paired" else name,
                    "matched_trials": a["n"], "delta_capped_s": a["time_diff_s"],
                    "low95_s": a["time_ci_s"][0], "high95_s": a["time_ci_s"][1],
                    "delta_contacts": a["contact_delta"], "avoided_contacts": a["avoided_contacts"],
                    "added_contacts": a["added_contacts"], "joint_arrivals": a["joint_arrivals"],
                    "delta_s_joint_arrivals": a["mean_time_joint_s"]
                })
    return {"Controller_Summary.csv": controllers, "Paired_Comparisons.csv": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare existing tables without writing")
    args = parser.parse_args()
    for name, rows in summaries().items():
        text = StringIO()
        out = csv.DictWriter(text, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
        path = DATA / name
        if args.check:
            if path.read_text(encoding="utf-8") != text.getvalue():
                raise SystemExit(f"Out of date: {path.name}")
        else:
            path.write_text(text.getvalue(), encoding="utf-8")
        print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
