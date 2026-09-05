import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import json
import gzip
import random
from sensitivity_simulation import simulate_sess
import toml
import argparse
import platform

matplotlib.use("MacOSX" if platform.system() == "Darwin" else "TkAgg")

"""
Simulate Simple Energy Storage Systems (SESS) on the best-ranked buses.

This script places SESS units on buses selected from precomputed bus rankings,
then runs nonlinear time-domain simulations of fault scenarios to evaluate
the improvement in system frequency stability.

Ranking options:
    - linear: Buses ranked using trajectory sensitivity analysis (fast, approximate).
    - simulation: Buses ranked using full nonlinear time-domain simulations
      (slower, more accurate).

Workflow:
    1. Load configuration parameters from a TOML file, including:
         • Case data (e.g., case39.xlsx)
         • Faulted bus and clearing time
         • Number of SESS units to place (n)
         • Maximum active power injection Pmax
         • Path to bus ranking files
    2. Read precomputed frequency response without SESS (base case).
       Compute the stability metric:
            F = ∫ (ω_COI − 1)² dt
    3. Select n buses for SESS placement:
         • Top-n ranked buses (default)
         • Or n random buses (optional toggle)
    4. Run nonlinear simulations with SESS placed at the chosen buses.
    5. Compare stability improvement (F0/F1 ratio).
    6. Save results to CSV and generate plots:
         • Frequency trajectories with and without SESS
         • Active power injections of each SESS

Outputs:
    - CSV files:
         <case>-rank_linear.csv : COI frequency trajectories (if rank=simulation)
         <case>-rank_nonlin.csv : COI frequency trajectories (if rank=linear)
         <case>-ESS-rank_lin.csv : Time series of SESS injections (if rank=linear)
    - Console results:
         • F0 (base-case stability metric)
         • F1 (with SESS stability metric)
         • F0/F1 improvement ratio
    - Plots:
         • COI frequency trajectories (before/after SESS placement)
         • SESS active power outputs at selected buses

Dependencies:
    - ANDES for system simulation
    - NumPy, Pandas, SciPy for computation and data handling
    - Matplotlib for visualization
    - gzip, json for reading compressed simulation results
    - toml for configuration parsing

Notes:
    - The choice of ranking method ("linear" vs. "simulation") determines which
      bus list is used for SESS placement.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="config.toml",
        help="Path to TOML config file",
    )
    parser.add_argument(
        "--section",
        type=str,
        default="case39",
        help="Section name in config.toml",
    )
    parser.add_argument(
        "--rank",
        choices=["simulation", "linear"],
        default="linear",
        help="Which bus rank file to use",
    )
    args = parser.parse_args()

    config = toml.load(args.config)
    params = config[args.section]
    if args.rank == "simulation":
        bus_rank_file = params["bus_rank_simulation"]
    else:
        bus_rank_file = params["bus_rank_linear"]
    case = params["case"]
    n = params["n"]
    Pmax = params["Pmax_n"]

    print(
        f"casedata = {case}.xlsx, n = {n}, Pmax = {Pmax}, bus_rank = {bus_rank_file}\n"
    )

    with gzip.open(f"all_sensitivities-{case}.json.gz", "rt") as f:
        text = f.read()
        data = json.loads(text)

    bus_fault = data["bus_fault"]
    ct = data["clearing_time"]
    t0 = np.array(data["t0"])
    omega0 = np.array(data["omega0"])
    F0 = np.trapz((omega0 - 1) ** 2, t0)
    print(f"F0 = {F0:.4e}")

    # List of buses by rand in descending order of A
    bus_rank = pd.read_csv(bus_rank_file)["bus"].to_list()

    # simulation (selected buses: by rank or random)
    select_random = False
    if select_random:
        buses = random.sample(bus_rank, n)
    else:
        buses = bus_rank[:n]
        # buses = buses_rank[-n:]
    t1, omega1, F1, P_SESS = simulate_sess(
        casedata=f"{case}.xlsx",
        bus_fault=bus_fault,
        clearing_time=ct,
        bus_sess=buses,
        Pmax=Pmax,
    )
    print(f"F1 = {F1:.4e}")
    print(f"F0/F1 = {F0 / F1:.5f}")

    plt.plot(t0, omega0, linewidth=1, label="$\\omega_{0}^{COI}$", color="b")
    plt.plot(t1, omega1, linewidth=1, label="$\\omega^{COI}$", color="r")
    plt.xlabel("Time (s)")
    plt.title(f"{case.capitalize()}: $P_{{max}} = {Pmax}$ pu, buses = {buses}")
    plt.grid()
    plt.legend()
    plt.show()

    data = pd.DataFrame(
        {
            "t0": pd.Series(t0),
            "omega0": pd.Series(omega0),
            "t1": pd.Series(t1),
            "omega1": pd.Series(omega1),
        },
    )
    if args.rank == "simulation":
        fname = f"{case}-rank_linear.csv"
    else:
        fname = f"{case}-rank_nonlin.csv"
    data.to_csv(fname, index=False, float_format="%.6f")

    for i, bus in enumerate(buses):
        plt.plot(t1, P_SESS[:, i], linewidth=1, label=f"$P_{{{bus}}}$")
    plt.xlabel("Time (s)")
    plt.title(f"{case.capitalize()}: $P_{{max}} = {Pmax}$ pu, buses = {buses}")
    plt.grid()
    plt.legend()
    plt.show()

    if args.rank == "linear":
        data = np.column_stack((t1, P_SESS))
        data = pd.DataFrame(data, columns=["t"] + buses)
        fname = f"{case}-ESS-rank_lin.csv"
        data.to_csv(fname, index=False, float_format="%.3f")
