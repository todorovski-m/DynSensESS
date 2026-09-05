import subprocess
import sys
import time
import csv

import pandas as pd


"""
Computational-cost scaling scan: linear (trajectory-sensitivity) vs.
nonlinear (full TDS) bus-ranking methods, case39 vs. case68.

Runs sensitivity_linear.py and sensitivity_simulation.py end-to-end
(as subprocesses, same as from the CLI) for each case, times wall-clock
execution, and records the candidate-bus count that drives each method's
cost. Output: timing-scan.csv, one row per (case, method).

This does not modify the existing pipeline scripts or config.toml.
"""

CASES = ["case39", "case68"]
METHODS = [
    ("linear", "sensitivity_linear.py"),
    ("nonlinear", "sensitivity_simulation.py"),
]


def candidate_bus_count(case, bus_fault):
    bus_df = pd.read_excel(f"{case}.xlsx", sheet_name="Bus")
    pv_df = pd.read_excel(f"{case}.xlsx", sheet_name="PV")
    slack_df = pd.read_excel(f"{case}.xlsx", sheet_name="Slack")

    n_bus = len(bus_df)
    pv_buses = set(pv_df["bus"])
    slack_buses = set(slack_df["bus"])
    candidates = [
        b
        for b in bus_df["idx"]
        if b not in pv_buses and b not in slack_buses and b != bus_fault
    ]
    return n_bus, len(candidates)


def main():
    import toml

    config = toml.load("config.toml")

    rows = []
    for case in CASES:
        bus_fault = config[case]["bus_fault"]
        n_bus, n_candidates = candidate_bus_count(case, bus_fault)

        for method, script in METHODS:
            log_path = f"timing_{case}_{method}.log"
            print(f"Running {script} for {case} (n_bus={n_bus}, candidates={n_candidates}) ...", flush=True)
            t0 = time.perf_counter()
            with open(log_path, "w") as log_f:
                subprocess.run(
                    [sys.executable, script, "--config", "config.toml", "--section", case],
                    check=True,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                )
            elapsed = time.perf_counter() - t0
            print(f"{case} / {method}: {elapsed:.2f} s", flush=True)
            rows.append(
                {
                    "case": case,
                    "n_bus": n_bus,
                    "n_candidates": n_candidates,
                    "method": method,
                    "time_s": elapsed,
                }
            )

    with open("timing-scan.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case", "n_bus", "n_candidates", "method", "time_s"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "time_s": f"{row['time_s']:.4f}"})

    print("\nWrote timing-scan.csv")


if __name__ == "__main__":
    main()
