"""Compare our custom Forward Euler integrator against SciPy solve_ivp
across three different time steps for a damped pendulum.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from pendulum_physics import PendulumParams, euler_integrate, pendulum_ode


def run_comparison() -> None:
    params = PendulumParams(g=9.81, L=1.0, m=1.0, b=0.35)
    t_span = (0.0, 12.0)
    y0 = [np.radians(75.0), 0.0]  # Initial angle 75 deg, released from rest

    # Three time steps to compare: coarse, medium, fine
    time_steps = [0.1, 0.02, 0.005]

    # High-accuracy SciPy reference curve on a dense time grid
    t_dense = np.linspace(t_span[0], t_span[1], 2401)
    ref_sol = solve_ivp(
        pendulum_ode,
        t_span,
        y0,
        args=(params,),
        method="RK45",
        t_eval=t_dense,
        rtol=1e-9,
        atol=1e-9,
    )
    if not ref_sol.success:
        raise RuntimeError(f"SciPy solve_ivp failed: {ref_sol.message}")

    fig, axes = plt.subplots(
        nrows=len(time_steps),
        ncols=2,
        figsize=(13, 9),
        constrained_layout=True,
    )
    fig.suptitle(
        "Damped Pendulum: Custom Forward Euler vs. SciPy solve_ivp (RK45)",
        fontsize=14,
        fontweight="bold",
    )

    print(f"{'dt (s)':>10} | {'Steps':>8} | {'Max |theta_err| (rad)':>22} | {'RMSE (rad)':>12}")
    print("-" * 62)

    for row, dt in enumerate(time_steps):
        # 1. Custom Euler integrator
        t_euler, y_euler = euler_integrate(pendulum_ode, t_span, y0, dt, params)

        # 2. SciPy evaluated at the exact same time points for error calculation
        scipy_at_dt = solve_ivp(
            pendulum_ode,
            t_span,
            y0,
            args=(params,),
            method="RK45",
            t_eval=t_euler,
            rtol=1e-9,
            atol=1e-9,
        )

        theta_err = np.abs(y_euler[0] - scipy_at_dt.y[0])
        max_err = float(np.max(theta_err))
        rmse = float(np.sqrt(np.mean(theta_err**2)))
        print(f"{dt:10.4f} | {len(t_euler) - 1:8d} | {max_err:22.6f} | {rmse:12.6f}")

        # Left column: Angle vs. Time
        ax_time = axes[row, 0]
        ax_time.plot(
            ref_sol.t,
            np.degrees(ref_sol.y[0]),
            label="SciPy solve_ivp (RK45)",
            color="tab:blue",
            linewidth=2.0,
        )
        ax_time.plot(
            t_euler,
            np.degrees(y_euler[0]),
            label=f"Euler (dt = {dt} s)",
            color="tab:red",
            linestyle="--",
            linewidth=1.5,
        )
        ax_time.set_title(f"Time Step dt = {dt} s  (Max Error = {np.degrees(max_err):.2f}°)")
        ax_time.set_xlabel("Time t (s)")
        ax_time.set_ylabel("Angle θ (deg)")
        ax_time.grid(True, alpha=0.3)
        ax_time.legend(loc="upper right", fontsize=9)

        # Right column: Phase Portrait (Angular velocity vs. Angle)
        ax_phase = axes[row, 1]
        ax_phase.plot(
            np.degrees(ref_sol.y[0]),
            ref_sol.y[1],
            label="SciPy solve_ivp",
            color="tab:blue",
            linewidth=1.8,
        )
        ax_phase.plot(
            np.degrees(y_euler[0]),
            y_euler[1],
            label=f"Euler (dt = {dt} s)",
            color="tab:red",
            linestyle="--",
            linewidth=1.3,
        )
        ax_phase.set_title(f"Phase Space (dt = {dt} s)")
        ax_phase.set_xlabel("Angle θ (deg)")
        ax_phase.set_ylabel("Angular Velocity ω (rad/s)")
        ax_phase.grid(True, alpha=0.3)
        ax_phase.legend(loc="upper right", fontsize=9)

    assets_dir = Path(__file__).parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    output_path = assets_dir / "euler_vs_scipy_comparison.png"
    fig.savefig(output_path, dpi=150)
    print(f"\nSaved comparison plot to: {output_path}")
    plt.show()


if __name__ == "__main__":
    run_comparison()
