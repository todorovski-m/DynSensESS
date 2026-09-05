import andes
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from scipy.interpolate import interp1d
from kvxopt import spmatrix, umfpack, matrix
from spmatrix_stack import hstack, vstack
import toml
import argparse
import platform

matplotlib.use("MacOSX" if platform.system() == "Darwin" else "TkAgg")

"""
Dynamic simulation and bus ranking using trajectory sensitivity analysis.

This script computes the ranking of buses for energy storage placement
based on trajectory sensitivity of the system frequency to active power
injections (PQinj). The workflow consists of:

1. Base-case simulation (s0):
   - Runs a dynamic simulation with a fault at a specified bus and clearing time.

2. Perturbed simulation (s1):
   - Same setup as the base case but with small active power probe injections
     (PQinj) placed at all candidate buses (excluding PV, Slack, and the faulted bus).
   - Jacobians are recorded during the simulation to evaluate linear sensitivities.

3. Sensitivity integration:
   - Linearized trajectory sensitivities are computed for each probe injection.
   - The perturbed COI frequency trajectory is reconstructed from the base case
     using the sensitivities and a specified maximum perturbation Pmax.

4. Ranking metric:
   - For each candidate bus, the integral of squared frequency deviation (F) is
     calculated from the perturbed trajectory.
   - Buses are ranked according to their F values, providing a sensitivity-based
     criterion for optimal placement of energy storage systems.

Outputs:
    - A CSV file named "<case>-bus_rank-linear.txt" containing buses and their F values.
    - Console output of bus ranking and corresponding scores.

Args (via config.toml):
    case (str): Case study name (expects file <case>.xlsx).
    bus_fault (int): Bus index where the fault is applied.
    clearing_time (float): Fault clearing time in seconds.
    Pmax (float): Maximum active power perturbation used for scaling sensitivities.

Dependencies:
    - ANDES for dynamic simulation and model setup.
    - UMFPACK (via cvxopt) for linear solves.
    - NumPy, SciPy for numerical routines.
    - Matplotlib (optional, for plotting).

Notes:
    - Stability metric F = ∫ (ω_COI - 1)^2 dt is used to quantify
      frequency deviation severity.
    - Probe injections (PQinj) are very small (0.001 pu) to approximate
      linear sensitivities without altering the dynamics significantly.
"""


def simulate_pqinj(casedata, bus_fault, clearing_time):
    s0 = andes.load(casedata, default_config=True, setup=False, no_output=True)
    s1 = andes.load(
        casedata, default_config=True, setup=False, no_output=True, pert="pert.py"
    )

    for ss in [s0, s1]:
        ss.add(model="Fault", bus=bus_fault, tf=1.0, tc=1.0 + clearing_time)

    PV = s0.PV.bus.v
    Slack = s0.Slack.bus.v
    buses = [b for b in s0.Bus.idx.v if b not in PV + Slack + [bus_fault]]
    for b in buses:
        s1.add(
            model="PQinj",
            idx=f"PQinj{b}",
            bus=b,
            Pin=0.001,
            Qin=0.0,
        )

    for ss in [s0, s1]:
        ss.jacobians = []
        ss.setup()
        ss.PFlow.run()
        ss.TDS.config.no_tqdm = 1  # turn off the progress bar
        ss.TDS.config.tf = 60.0  # simulation time
        ss.TDS.config.criteria = 0  # turn off the criteria check
        ss.PQ.config.p2z = 1.0
        ss.PQ.config.q2z = 1.0
        ss.TDS.run()

    return s0, s1


def is_singular(A):
    n, m = A.size
    if n != m:
        raise ValueError("Matrix must be square.")
    B = matrix(n * [1.0])
    try:
        umfpack.linsolve(A, B)
        return False
    except Exception:
        return True


def dense_to_sparse(z):
    """
    Convert dense kvxopt matrix to sparse using numpy for indexing
    """
    m, n = z.size
    v = np.array(z).reshape(m, n)  # convert to numpy array
    i, j = np.nonzero(v)  # indices of nonzeros
    v_nz = v[i, j]  # corresponding values
    return spmatrix(v_nz, i, j, (m, n))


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
    s0, s1 = simulate_pqinj(
        casedata=f"{case}.xlsx",
        bus_fault=bus_fault,
        clearing_time=ct,
    )
    PQinj_buses = s1.PQinj.bus.v

    n_x = len(s1.dae.x_name)
    n_y = len(s1.dae.y_name)

    idx_omega = s1.COI.wgen.a
    idx_omega = idx_omega.tolist()
    n_omega = len(idx_omega)
    k = [list(s1.GENCLS.omega.a).index(k) for k in idx_omega]
    M = s1.GENCLS.M.v[k]

    idx_z, idx_p = [], []
    for k, name in enumerate(s1.dae.y_name):
        if name.startswith("Pout PQinj"):
            idx_p.append(k)
        elif name.startswith("Qout PQinj"):
            idx_p.append(k)
        else:
            idx_z.append(k)
    n_z = len(idx_z)
    n_p = len(idx_p)

    # initial conditions x_p(0) = 0
    x_p = spmatrix([], [], [], (n_x, n_p))
    omega_p = matrix(0.0, (n_omega, n_p // 2))

    # initial conditions for z_p
    gy_k = s1.jacobians[0]["gy"]  # jacobian at t = 0
    # slices of gy for variables zz and zp
    gy_k_zz = gy_k[:n_z, :n_z]
    gy_k_zp = gy_k[:n_z, n_z:]
    # equivalent of -(g_y^{zz})^{-1} g_y^{zp}
    z_p = matrix(gy_k_zp)  # the input to linsolve must be dense matrix
    umfpack.linsolve(-gy_k_zz, z_p)
    # convert dense to sparse matrix
    z_p = dense_to_sparse(z_p)

    derivatives = [{"t": 0.0, "omega_p": omega_p}]
    njac = len(s1.jacobians)
    for k in range(njac - 1):
        # integration step
        tk = s1.jacobians[k]["t"]
        tk1 = s1.jacobians[k + 1]["t"]
        h = tk1 - tk

        # if k > 5:
        #     continue

        fx_k = s1.jacobians[k]["fx"]
        fy_k = s1.jacobians[k]["fy"]
        gx_k = s1.jacobians[k]["gx"]
        gy_k = s1.jacobians[k]["gy"]
        fy_k_z = fy_k[:, :n_z]
        fy_k_p = fy_k[:, n_z:]
        gx_k_z = gx_k[:n_z, :]
        gx_k_p = gx_k[n_z:, :]
        gy_k_zz = gy_k[:n_z, :n_z]
        gy_k_zp = gy_k[:n_z, n_z:]
        gy_k_pz = gy_k[n_z:, :n_z]
        gy_k_pp = gy_k[n_z:, n_z:]

        fx_kp1 = s1.jacobians[k + 1]["fx"]
        fy_kp1 = s1.jacobians[k + 1]["fy"]
        gx_kp1 = s1.jacobians[k + 1]["gx"]
        gy_kp1 = s1.jacobians[k + 1]["gy"]
        fy_kp1_z = fy_kp1[:, :n_z]
        fy_kp1_p = fy_kp1[:, n_z:]
        gx_kp1_z = gx_kp1[:n_z, :]
        gx_kp1_p = gx_kp1[n_z:, :]
        gy_kp1_zz = gy_kp1[:n_z, :n_z]
        gy_kp1_zp = gy_kp1[:n_z, n_z:]
        gy_kp1_pz = gy_kp1[n_z:, :n_z]
        gy_kp1_pp = gy_kp1[n_z:, n_z:]

        E = spmatrix(1.0, range(n_x), range(n_x), (n_x, n_x))
        row1 = hstack(E - h / 2 * fx_kp1, -h / 2 * fy_kp1_z)
        row2 = hstack(gx_kp1_z, gy_kp1_zz)
        F = vstack(row1, row2)

        row1 = x_p + h / 2 * (fx_k * x_p + fy_k_z * z_p + fy_k_p + fy_kp1_p)
        RHS = vstack(row1, -gy_kp1_zp)

        RHS = matrix(RHS)  # the input to linsolve must be dense matrix
        umfpack.linsolve(F, RHS)

        idx_pin = list(range(n_p // 2))
        omega_p = RHS[idx_omega, idx_pin]
        derivatives.append({"t": tk1, "omega_p": omega_p})

        idx_x = list(range(n_x))
        x_p = dense_to_sparse(RHS[idx_x, :])
        idx_z = list(range(n_x, n_x + n_z))
        z_p = dense_to_sparse(RHS[idx_z, :])

    t0 = s0.dae.ts.t
    t1 = s1.dae.ts.t
    omega0 = s0.dae.ts.y[:, s0.COI.omega.a[0]]
    omega1 = s1.dae.ts.y[:, s1.COI.omega.a[0]]

    results = {}
    dp = -Pmax
    for k, bus in enumerate(PQinj_buses):
        omega_p_vals = [np.array(d["omega_p"][:, k]).flatten() for d in derivatives]
        omega_p_coi = [np.dot(omega, M) / np.sum(M) for omega in omega_p_vals]
        omega_p_coi = np.array(omega_p_coi)
        # interpolate omega_coi over t0
        fun = interp1d(
            t1, omega_p_coi, kind="linear", bounds_error=False, fill_value=np.nan
        )
        omega_p_coi = fun(t0)
        omega2 = omega0 + omega_p_coi * dp
        F = np.trapz((omega2 - 1) ** 2, t0)
        results[bus] = F

    # Rank buses by value of F
    ranked = sorted(results.items(), key=lambda x: x[1])
    with open(f"{case}-bus_rank-linear.txt", "w") as f:
        f.write("bus,F\n")
        for bus, score in ranked:
            f.write(f"{bus},{score:.4e}\n")
            print(f"bus: {bus}, F = {score:.4e}")

    # plt.plot(t0, omega0, linewidth=1, label="$\\omega_0^{{COI}}$")
    # plt.plot(t1, omega1, linewidth=1, label="$\\omega^{{COI}}$")
    # F0 = np.trapz((omega0 - 1) ** 2, t0)
    # F1 = np.trapz((omega1 - 1) ** 2, t1)
    # print(f"F0 = {F0:.4e}")
    # print(f"F1 = {F1:.4e}")
    # plt.xlabel("Time (s)")
    # plt.title(f"$t_c = {ct}$ s")
    # plt.grid()
    # plt.legend()
    # plt.show()
