import gzip
import json
import random

import numpy as np
import pandas as pd
import toml

from sensitivity_simulation import simulate_sess


"""
Random-baseline comparison for ESS bus placement.

For each case, compares the stability metric F = integral (omega_COI - 1)^2 dt
achieved by placing n SESS units at:
    - the top-n buses from the linear (trajectory-sensitivity) ranking
    - the top-n buses from the nonlinear (simulation-based) ranking
    - N_TRIALS random draws of n buses (uniform, without replacement) from
      the same candidate-bus pool

Candidate pool = all buses excluding PV, Slack, and the faulted bus (same
definition used throughout the pipeline, taken from the bus_rank files).

Outputs:
    <case>-random_baseline.csv  : one row per random trial (buses, F1)
    random-baseline-summary.csv : one row per case, with F0, F1 for both
                                   ranked selections, and summary stats
                                   (mean/std/min/max, and what percentage of
                                   random trials are worse than each ranked
                                   selection) over the random trials.

Reproducible via a fixed RNG seed (default 42). Lower F = better stability.
"""

CASES = ["case39", "case39s", "case68", "case68s"]
N_TRIALS = 100
SEED = 42


def load_case(section, config):
    params = config[section]
    case = params["case"]
    n = params["n"]
    Pmax = params["Pmax_n"]

    with gzip.open(f"all_sensitivities-{case}.json.gz", "rt") as f:
        data = json.loads(f.read())

    bus_fault = data["bus_fault"]
    ct = data["clearing_time"]
    t0 = np.array(data["t0"])
    omega0 = np.array(data["omega0"])
    F0 = np.trapz((omega0 - 1) ** 2, t0)

    bus_rank_lin = pd.read_csv(params["bus_rank_linear"])["bus"].to_list()
    bus_rank_sim = pd.read_csv(params["bus_rank_simulation"])["bus"].to_list()
    candidates = bus_rank_sim  # same bus universe in both rank files

    return dict(
        case=case,
        n=n,
        Pmax=Pmax,
        bus_fault=bus_fault,
        ct=ct,
        F0=F0,
        bus_rank_lin=bus_rank_lin,
        bus_rank_sim=bus_rank_sim,
        candidates=candidates,
    )


def run_case(section, config, rng):
    p = load_case(section, config)
    case, n, Pmax, bus_fault, ct = p["case"], p["n"], p["Pmax"], p["bus_fault"], p["ct"]

    def F1_for(buses):
        _, _, F1, _ = simulate_sess(
            casedata=f"{case}.xlsx",
            bus_fault=bus_fault,
            clearing_time=ct,
            bus_sess=buses,
            Pmax=Pmax,
        )
        return F1

    top_lin = p["bus_rank_lin"][:n]
    top_sim = p["bus_rank_sim"][:n]
    F1_top_lin = F1_for(top_lin)
    F1_top_sim = F1_for(top_sim)
    print(f"{case}: F0={p['F0']:.4e}  F1_top_linear={F1_top_lin:.4e} (buses={top_lin})  "
          f"F1_top_simulation={F1_top_sim:.4e} (buses={top_sim})", flush=True)

    trials = []
    for i in range(N_TRIALS):
        buses = rng.sample(p["candidates"], n)
        F1 = F1_for(buses)
        trials.append({"trial": i, "buses": ";".join(map(str, buses)), "F1": F1})
        print(f"{case} random trial {i + 1}/{N_TRIALS}: buses={buses} F1={F1:.4e}", flush=True)

    trials_df = pd.DataFrame(trials)
    trials_df.to_csv(f"{case}-random_baseline.csv", index=False, float_format="%.6e")

    F1_rand = trials_df["F1"].to_numpy()
    pct_worse_than_top_lin = float(np.mean(F1_rand >= F1_top_lin) * 100)
    pct_worse_than_top_sim = float(np.mean(F1_rand >= F1_top_sim) * 100)

    return dict(
        case=case,
        n=n,
        F0=p["F0"],
        F1_top_linear=F1_top_lin,
        F1_top_simulation=F1_top_sim,
        F1_random_mean=F1_rand.mean(),
        F1_random_std=F1_rand.std(ddof=1),
        F1_random_min=F1_rand.min(),
        F1_random_max=F1_rand.max(),
        pct_random_worse_than_top_linear=pct_worse_than_top_lin,
        pct_random_worse_than_top_simulation=pct_worse_than_top_sim,
        n_trials=N_TRIALS,
    )


def main():
    config = toml.load("config.toml")
    rng = random.Random(SEED)

    summary = []
    for section in CASES:
        print(f"\n=== {section} ===", flush=True)
        summary.append(run_case(section, config, rng))

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv("random-baseline-summary.csv", index=False, float_format="%.6e")
    print("\nWrote random-baseline-summary.csv")


if __name__ == "__main__":
    main()
