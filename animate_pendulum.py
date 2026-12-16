import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from pendulum_physics import (
    PendulumParams,
    angle_to_cartesian,
    euler_integrate,
    pendulum_ode,
)


def compute_motion(params, t_span, y0, dt_frame, dt_euler):
    """Precompute pendulum trajectories for both SciPy RK45 and Forward Euler."""
    # Uniform timestamp for smooth animation playback
    t_frames = np.arange(t_span[0], t_span[1] + 1e-12, dt_frame)

    # High-precision reference solution using adaptive Runge-Kutta (RK45)
    scipy_sol = solve_ivp(
        pendulum_ode,
        t_span,
        y0,
        args=(params,),
        method="RK45",
        t_eval=t_frames,
        rtol=1e-9,
        atol=1e-9,
    )
    theta_scipy = scipy_sol.y[0]

    # Forward Euler integration, resampled onto the animation time grid
    t_euler, y_euler = euler_integrate(pendulum_ode, t_span, y0, dt_euler, params)
    theta_euler = np.interp(t_frames, t_euler, y_euler[0])

    # Convert angular positions (rad) to (x, y) coordinates (m) for plotting
    x_scipy, y_scipy = angle_to_cartesian(theta_scipy, params.L)
    x_euler, y_euler_xy = angle_to_cartesian(theta_euler, params.L)

    return (
        t_frames,
        np.degrees(theta_scipy),
        np.degrees(theta_euler),
        (x_scipy, y_scipy),
        (x_euler, y_euler_xy),
    )


def setup_figure(L, t_span, max_deg, dt_euler):
    """Initialize the two-panel figure and empty line artists for animation."""
    fig, (ax_sim, ax_plot) = plt.subplots(
        1, 2, figsize=(12, 5.5), constrained_layout=True
    )
    fig.suptitle(
        "Damped Pendulum: SciPy (RK45) vs. Forward Euler",
        fontsize=13,
        fontweight="bold",
    )

    # Left subplot: physical pendulum motion in 2D space
    bound = L * 1.25
    ax_sim.set(
        xlim=(-bound, bound),
        ylim=(-bound, bound * 0.4),
        aspect="equal",
        title="Physical Motion",
        xlabel="x (m)",
        ylabel="y (m)",
    )
    ax_sim.grid(True, alpha=0.3)
    ax_sim.plot(0, 0, "ko", markersize=6)  # Fixed pivot at the origin

    # Empty artists for the two pendulum rods/bobs, motion trail, and status readout
    (rod_scipy,) = ax_sim.plot(
        [], [], "o-", lw=2.5, markersize=12, color="tab:blue", label="SciPy RK45"
    )
    (rod_euler,) = ax_sim.plot(
        [], [], "o--", lw=1.8, markersize=9, color="tab:red", alpha=0.85, label=f"Euler (dt={dt_euler}s)"
    )
    (trail,) = ax_sim.plot([], [], "-", lw=1.2, color="tab:blue", alpha=0.35)
    status = ax_sim.text(0.03, 0.92, "", transform=ax_sim.transAxes, fontsize=10)
    ax_sim.legend(loc="upper right", fontsize=9)

    # Right subplot: angular displacement theta(t) over time
    ax_plot.set(
        xlim=t_span,
        ylim=(-max_deg, max_deg),
        title="Angle θ(t) Over Time",
        xlabel="Time t (s)",
        ylabel="Angle θ (deg)",
    )
    ax_plot.grid(True, alpha=0.3)
    ax_plot.axhline(0, color="gray", lw=0.8, ls=":")  # Equilibrium reference line

    (curve_scipy,) = ax_plot.plot([], [], lw=2.0, color="tab:blue", label="SciPy RK45")
    (curve_euler,) = ax_plot.plot(
        [], [], lw=1.4, ls="--", color="tab:red", label=f"Euler (dt={dt_euler}s)"
    )
    ax_plot.legend(loc="upper right", fontsize=9)

    return fig, rod_scipy, rod_euler, trail, curve_scipy, curve_euler, status


def main():
    # Physical constants and simulation configuration
    params = PendulumParams(g=9.81, L=1.0, m=1.0, b=0.35)
    t_span = (0.0, 12.0)               # Simulate from 0 to 12 seconds
    y0 = [np.radians(75.0), 0.0]       # Initial state: 75 deg angle, 0 rad/s velocity
    dt_frame = 0.02                    # Frame interval (0.02 s = 50 fps)
    dt_euler = 0.08                    # Coarse Euler time step to highlight drift

    # Precompute all trajectories and set symmetric y-axis bounds with 10% padding
    t, deg_scipy, deg_euler, (xs, ys), (xe, ye) = compute_motion(
        params, t_span, y0, dt_frame, dt_euler
    )
    max_deg = np.max(np.abs([deg_scipy, deg_euler])) * 1.1

    fig, rod_scipy, rod_euler, trail, curve_scipy, curve_euler, status = setup_figure(
        params.L, t_span, max_deg, dt_euler
    )

    def update(i):
        """Update pendulum positions, trailing path, and angle curves at frame i."""
        rod_scipy.set_data([0.0, xs[i]], [0.0, ys[i]])
        rod_euler.set_data([0.0, xe[i]], [0.0, ye[i]])

        # Keep a sliding window of the last 35 points for the motion trail
        start = max(0, i - 35)
        trail.set_data(xs[start : i + 1], ys[start : i + 1])

        # Draw angle history from t = 0 up to the current frame
        curve_scipy.set_data(t[: i + 1], deg_scipy[: i + 1])
        curve_euler.set_data(t[: i + 1], deg_euler[: i + 1])
        status.set_text(f"t = {t[i]:4.2f} s\nθ_scipy = {deg_scipy[i]:+6.1f}°")
        return rod_scipy, rod_euler, trail, curve_scipy, curve_euler, status

    # Keep a reference (`ani`) so Matplotlib doesn't garbage-collect the animation
    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(t),
        interval=dt_frame * 1000,
        blit=True,
    )
    plt.show()


if __name__ == "__main__":
    main()