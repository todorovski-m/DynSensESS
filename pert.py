"""
A pert file template.
"""


def pert(t, system):
    """
    Perturbation function called at each step.

    The function needs to be named ``pert`` and takes two positional arguments:
    ``t`` for the simulation time, and ``system`` for the system object.
    Arbitrary logic and calculations can be applied in this function to
    ``system``.

    Parameters
    ----------
    t : float
        Simulation time.
    system : andes.system.System
        System object supplied by the simulator.

    """
    jac = {
        "t": float(t),
        "fx": system.dae.fx,
        "fy": system.dae.fy,
        "gx": system.dae.gx,
        "gy": system.dae.gy,
    }
    system.jacobians.append(jac)
