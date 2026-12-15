"""Animate a damped pendulum using Matplotlib FuncAnimation, comparing
a coarse Forward Euler simulation against SciPy solve_ivp in real time.
"""

import argparse
from collections import deque
from pathlib import Path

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


def build_animation(save_gif: bool = False) -> None:
    params = PendulumParams(g=9.81, L=1.0, m=1.0, b=0.35)
    t_span = (0.0, 12.0)
    y0 = [np.radians(75.0), 0.0]

    # 50 fps animation grid (0.02 s between frames)
    dt_frame = 0.02
    t_frames = np.arange(t_span[0], t_span[1] + 1e-12, dt_frame)

    # 1. Accurate reference via SciPy solve_ivp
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
    if not scipy_sol.success:
        raise RuntimeError(f"SciPy solve_ivp failed: {scipy_sol.message}")
    theta_scipy = scipy_sol.y[0]

    # 2. Coarse Forward Euler (dt = 0.08 s) interpolated onto animation frames
    dt_euler = 0.08
    t_euler, y_euler = euler_integrate(pendulum_ode, t_span, y0, dt_euler, params)
    theta_euler = np.interp(t_frames, t_euler, y_euler[0])

    # Precompute Cartesian coordinates for all frames
    x_scipy, y_scipy = angle_to_cartesian(theta_scipy, params.L)
    x_euler, y_euler_cart = angle_to_cartesian(theta_euler, params.L)

    # Set up figure with two panels: physical pendulum (left) & angle plot (right)
    fig, (ax_sim, ax_plot) = plt.subplots(
        1, 2, figsize=(12, 5.5), constrained_layout=True
    )
    fig.suptitle(
        "Damped Pendulum Animation: SciPy (RK45) vs. Coarse Euler",
        fontsize=13,
        fontweight="bold",
    )

    # Left panel: Pendulum geometry
    bound = params.L * 1.25
    ax_sim.set_xlim(-bound, bound)
    ax_sim.set_ylim(-bound, bound * 0.4)
    ax_sim.set_aspect("equal")
    ax_sim.grid(True, alpha=0.3)
    ax_sim.set_title("Physical Motion")
    ax_sim.set_xlabel("x (m)")
    ax_sim.set_ylabel("y (m)")
    ax_sim.plot(0, 0, "ko", markersize=6)  # Pivot

    (rod_scipy,) = ax_sim.plot([], [], "o-", lw=2.5, markersize=12, color="tab:blue", label="SciPy RK45")
    (rod_euler,) = ax_sim.plot([], [], "o--", lw=1.8, markersize=9, color="tab:red", alpha=0.85, label=f"Euler (dt={dt_euler}s)")
    (trail_scipy,) = ax_sim.plot([], [], "-", lw=1.2, color="tab:blue", alpha=0.35)
    time_text = ax_sim.text(0.03, 0.92, "", transform=ax_sim.transAxes, fontsize=10)
    ax_sim.legend(loc="upper right", fontsize=9)

    # Right panel: Angle theta(t) evolving over time
    ax_plot.set_xlim(t_span[0], t_span[1])
    max_deg = np.degrees(np.max(np.abs([theta_scipy, theta_euler]))) * 1.1
    ax_plot.set_ylim(-max_deg, max_deg)
    ax_plot.grid(True, alpha=0.3)
    ax_plot.set_title("Angle θ(t) Over Time")
    ax_plot.set_xlabel("Time t (s)")
    ax_plot.set_ylabel("Angle θ (deg)")
    ax_plot.axhline(0, color="gray", lw=0.8, ls=":")

    (curve_scipy,) = ax_plot.plot([], [], lw=2.0, color="tab:blue", label="SciPy RK45")
    (curve_euler,) = ax_plot.plot([], [], lw=1.4, ls="--", color="tab:red", label=f"Euler (dt={dt_euler}s)")
    ax_plot.legend(loc="upper right", fontsize=9)

    history_len = 35
    trail_x: deque[float] = deque(maxlen=history_len)
    trail_y: deque[float] = deque(maxlen=history_len)

    def init():
        trail_x.clear()
        trail_y.clear()
        rod_scipy.set_data([], [])
        rod_euler.set_data([], [])
        trail_scipy.set_data([], [])
        curve_scipy.set_data([], [])
        curve_euler.set_data([], [])
        time_text.set_text("")
        return rod_scipy, rod_euler, trail_scipy, curve_scipy, curve_euler, time_text

    def update(frame_idx: int):
        xs, ys = x_scipy[frame_idx], y_scipy[frame_idx]
        xe, ye = x_euler[frame_idx], y_euler_cart[frame_idx]

        if frame_idx == 0:
            trail_x.clear()
            trail_y.clear()
        trail_x.append(xs)
        trail_y.append(ys)

        rod_scipy.set_data([0.0, xs], [0.0, ys])
        rod_euler.set_data([0.0, xe], [0.0, ye])
        trail_scipy.set_data(list(trail_x), list(trail_y))

        t_slice = t_frames[: frame_idx + 1]
        curve_scipy.set_data(t_slice, np.degrees(theta_scipy[: frame_idx + 1]))
        curve_euler.set_data(t_slice, np.degrees(theta_euler[: frame_idx + 1]))

        time_text.set_text(
            f"t = {t_frames[frame_idx]:4.2f} s\n"
            f"θ_scipy = {np.degrees(theta_scipy[frame_idx]):+6.1f}°"
        )
        return rod_scipy, rod_euler, trail_scipy, curve_scipy, curve_euler, time_text

    # Keep a strong reference to `ani` so Matplotlib doesn't garbage-collect it
    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(t_frames),
        init_func=init,
        interval=dt_frame * 1000,
        blit=True,
    )

    if save_gif:
        assets_dir = Path(__file__).parent / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        gif_path = assets_dir / "damped_pendulum.gif"
        print(f"Saving animation to {gif_path} (this may take a few seconds)...")
        ani.save(gif_path, writer="pillow", fps=int(round(1.0 / dt_frame)))
        print("Saved GIF successfully.")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Animate a damped pendulum.")
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save animation as damped_pendulum.gif instead of opening an interactive window.",
    )
    args = parser.parse_args()
    build_animation(save_gif=args.save)