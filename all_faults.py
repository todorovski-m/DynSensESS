import andes
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import json
import gzip
import toml
import argparse
import platform

matplotlib.use("MacOSX" if platform.system() == "Darwin" else "TkAgg")


def all_faults(casedata, clearing_time):
    """
    Simulate a three-phase fault at each bus in a power system and compute
    a stability metric for trajectory sensitivity analysis.

    For each bus in the system:
        1. Loads the system case data.
        2. Applies a fault with specified clearing time.
        3. Runs power flow and time-domain simulations.
        4. Calculates the integral of squared frequency deviations (F)
           if the system remains stable.

    Args:
        casedata (str): Path to the case data file compatible with ANDES.
        clearing_time (float): Fault clearing time in seconds (added to t0 = 1.0 s).

    Returns:
        dict: A dictionary where each key is a bus index and each value is another dict with:
            - 't' (numpy.ndarray): Time vector of the simulation.
            - 'omega' (numpy.ndarray): COI angular velocity over time.
            - 'F' (float): Integral of squared frequency deviation if stable, 0 otherwise.

    Notes:
        - Stability is determined by whether the simulation reaches the final time
          and the final COI frequency deviation is below 0.0005 pu.
        - The function prints the bus being simulated and the corresponding F value.
    """
    ss = andes.load(casedata, default_config=True, setup=False, no_output=True)
    buses = ss.Bus.idx.v

    results = {}
    for bus in buses:
        print(f"\nBus: {bus}")
        ss = andes.load(casedata, default_config=True, setup=False, no_output=True)

        ss.add(model="Fault", bus=bus, tf=1.0, tc=1.0 + clearing_time)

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
        is_stable = t[-1] == ss.TDS.config.tf and abs(omega[-1] - 1) <= 0.0005
        if is_stable:
            F = np.trapz((omega - 1) ** 2, t)
        else:
            F = 0.0
        print(f"F = {F:.4e}")
        results[bus] = {"t": t.copy(), "omega": omega.copy(), "F": F}
        # plt.plot(t, omega)
        # plt.title(f"bus: {bus}, stable: {is_stable}")
        # plt.show()

    return results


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
    ct = params["clearing_time"]
    case = params["case"]

    print(f"casedata = {case}.xlsx, clearing_time = {ct}")

    results = all_faults(casedata=f"{case}.xlsx", clearing_time=ct)

    maxF = float("-inf")
    maxBus = None
    for bus in results:
        if results[bus]["F"] > maxF:
            maxBus = bus
            maxF = results[bus]["F"]

    worst = f"Largest F = {maxF:.4e} for fault at bus {maxBus}"
    print(worst)
    with open(f"worst_fault-{case}.txt", "w") as f:
        f.write(worst)

    t = results[maxBus]["t"]
    omega = results[maxBus]["omega"]
    plt.plot(t, omega, linewidth=1, label="$\\omega_{{COI}}$")
    plt.xlabel("Time (s)")
    plt.title(f"{case.capitalize()}: $t_c = {ct}$ s, bus = {maxBus}")
    plt.grid()
    plt.legend()
    plt.show()

    results_lists = {
        bus: {
            "t": data["t"].tolist(),
            "omega": data["omega"].tolist(),
            "F": float(data["F"]),
        }
        for bus, data in results.items()
    }
    with gzip.open(f"all_faults-{case}.json.gz", "wt") as f:
        json.dump(results_lists, f)
