"""Run on mean face RGB CSV or pre-extracted body features; no camera access."""
import argparse
import csv
import json
from pathlib import Path
from core import estimate_pulse, pose_candidate, IncidentTracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["pulse", "pose"])
    parser.add_argument("csv", type=Path)
    parser.add_argument("--method", default="POS", choices=["POS", "GREEN"])
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if args.kind == "pulse":
        timestamps = [float(row["timestamp_s"]) for row in rows]
        rgb = [[float(row[c]) for c in ["r", "g", "b"]] for row in rows]
        result = estimate_pulse(timestamps, rgb, method=args.method).as_dict()
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        tracker = IncidentTracker()
        for row in rows:
            quality = float(row["quality"])
            features = {k: float(row[k]) for k in
                        ["hip_drop_torso", "trunk_angle_change_deg", "post_change_motion"]}
            result = pose_candidate(features, quality)
            result.update(tracker.update(result["status"] == "possible_fall",
                                         result["status"] != "unavailable"))
            result["timestamp_s"] = float(row["timestamp_s"])
            print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
