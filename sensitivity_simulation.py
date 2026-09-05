import andes
import numpy as np
from scipy.interpolate import interp1d
import json
import gzip
import matplotlib
import toml
import argparse
import platform

matplotlib.use("MacOSX" if platform.system() == "Darwin" else "TkAgg")

"""
Bus ranking using full nonlinear time-domain simulations with SESS placement.

This script evaluates the impact of placing a Simple Energy Storage System (SESS)
at different buses by repeatedly running nonlinear time-domain simulations. Each
candidate bus is ranked according to its influence on system frequency stability.

Workflow:
    1. Base-case simulation:
       - A fault is applied at the specified bus and cleared after the given
         clearing time.
       - The frequency trajectory of the center-of-inertia (COI) is recorded.

    2. Perturbed simulations with SESS:
       - For each candidate bus (excluding PV, Slack, and the faulted bus),
         an SESS controller is added with maximum active power output Pmax.
       - Time-domain simulations are re-run with the same fault scenario.
       - Frequency deviation trajectories and SESS power injections are recorded.

    3. Ranking metric:
       - For each candidate bus, the integral of squared frequency deviations
         (F = ∫ (ω_COI − 1)^2 dt) is computed.
       - Buses are ranked according to their F values, providing a nonlinear
         simulation-based criterion for optimal SESS placement.

Outputs:
    - A compressed JSON file (all_sensitivities-<case>.json.gz) containing:
        • Base-case and perturbed frequency trajectories
        • Sensitivity estimates
        • F metrics for each bus
    - A CSV file (<case>-bus_rank.txt) listing buses and their F values in
      ascending order.

Args (via config.toml):
    case (str): Case study name (expects file <case>.xlsx).
    bus_fault (int): Bus index where the fault is applied.
    clearing_time (float): Fault clearing time in seconds.
    Pmax (float): Maximum active power injection/absorption of the SESS.

Dependencies:
    - ANDES for system modeling and dynamic simulation.
    - NumPy, SciPy for numerical routines.
    - gzip, json for results storage.
    - Matplotlib (optional, for plotting trajectories).

Notes:
    - Unlike the linear trajectory sensitivity method, this approach relies on
      full nonlinear time-domain simulations, making it more accurate but also
      more computationally intensive.
"""


def simulate_sess(casedata, bus_fault, clearing_time=0.1, bus_sess=None, Pmax=0.5):
    ss = andes.load(casedata, default_config=True, setup=False, no_output=True)

    ss.add(model="Fault", bus=bus_fault, tf=1.0, tc=1.0 + clearing_time)

    if bus_sess:
        if isinstance(bus_sess, int):
            bus_sess = [bus_sess]
        for bus in bus_sess:
            ss.add(
                model="BusFreq",
                idx=f"f{bus}",
                bus=bus,
                Tf=0.02,
                Tw=0.5,
                fn=60,
            )
            ss.add(
                model="SESS",
                idx=f"SESS{bus}",
                bus=bus,
                dbf=0.02 / 60 * 0,
                Tf=0.02,
                T1=3.0,
                T2=0.5,
                K=Pmax / 0.003,  # 0.003 pu change in f gives Pmax,
                T=0.026,
                Pmin=-Pmax,
                Pmax=Pmax,
            )

    ss.setup()
    ss.PFlow.run()
    ss.TDS.config.no_tqdm = 1  # turn off the progress bar
    ss.TDS.config.tf = 60.0  # simulation time
    ss.TDS.config.criteria = 0  # turn off the criteria check
    ss.PQ.config.p2z = 1.0
    ss.PQ.config.q2z = 1.0
    ss.TDS.run()
    t = ss.dae.ts.t
    omega = ss.dae.ts.y[:, ss.COI.omega.a[0]]
    F = np.trapz((omega - 1) ** 2, t)

    P_SESS = ss.dae.ts.y[:, ss.SESS.Pout.a]

    return t, omega, F, P_SESS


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
    args = parser.parse_args()

    config = toml.load(args.config)
    params = config[args.section]
    bus_fault = params["bus_fault"]
    ct = params["clearing_time"]
    case = params["case"]
    Pmax = params["Pmax"]

    print(
        f"casedata = {case}.xlsx, clearing_time = {ct}, bus_fault = {bus_fault}, Pmax = {Pmax}\n"
    )

    results = {}

    ss = andes.load(f"{case}.xlsx", default_config=True, setup=False, no_output=True)
    PV = ss.PV.bus.v
    Slack = ss.Slack.bus.v
    buses = [b for b in ss.Bus.idx.v if b not in PV + Slack + [bus_fault]]

    t0, omega0, _, _ = simulate_sess(
        casedata=f"{case}.xlsx",
        bus_fault=bus_fault,
        clearing_time=ct,
    )
    results["bus_fault"] = bus_fault
    results["clearing_time"] = ct
    results["Pmax"] = Pmax
    results["t0"] = t0.tolist()
    results["omega0"] = omega0.tolist()

    for bus in buses:
        print(f"\nBus: {bus}")
        t, omega, F, P_SESS = simulate_sess(
            casedata=f"{case}.xlsx",
            bus_fault=bus_fault,
            clearing_time=ct,
            bus_sess=bus,
            Pmax=Pmax,
        )
        # interpolate omega over t0
        fun = interp1d(t, omega, kind="linear", bounds_error=False, fill_value=np.nan)
        omega1 = fun(t0)
        sensitivity = (omega1 - omega0) / Pmax
        results[bus] = {"sensitivity": sensitivity.tolist(), "F": F}

    with gzip.open(f"all_sensitivities-{case}.json.gz", "wt") as f:
        json.dump(results, f)

    # Rank buses by value of F
    F = {bus: results[bus]["F"] for bus in buses}
    ranked = sorted(F.items(), key=lambda x: x[1])
    with open(f"{case}-bus_rank.txt", "w") as f:
        f.write("bus,F\n")
        for bus, score in ranked:
            f.write(f"{bus},{score:.4e}\n")
            print(f"bus: {bus}, F = {score:.4e}")
