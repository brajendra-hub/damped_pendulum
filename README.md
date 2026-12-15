# Damped Pendulum Simulation & Animation (Euler vs. SciPy)

A from-scratch Python numerical simulation and real-time animation of a **nonlinear damped simple pendulum**. This project implements a custom **Forward Euler** integrator, compares its accuracy and phase-space behavior against **SciPy's `solve_ivp` (`RK45`)** across three time steps, and animates the physical motion alongside the $\theta(t)$ trajectory using **Matplotlib**.

---

## Visual Intuition (Looping Animations)

Both animations below are adapted from Grant Sanderson's (*3Blue1Brown*) visual introduction to ordinary differential equations ([*Differential equations, a tourist's guide | DE1*](https://www.youtube.com/watch?v=p_di4Zn4wz4)):

<table>
  <tr>
    <th width="50%">1. Pendulum Phase Space</th>
    <th width="50%">2. Euler's Method Stepping</th>
  </tr>
  <tr>
    <td align="center">
      <img src="assets/pend-phase.gif" alt="3Blue1Brown Pendulum Phase Space Animation" width="100%" />
    </td>
    <td align="center">
      <img src="assets/euler-method.gif" alt="3Blue1Brown Euler Method Animation" width="100%" />
    </td>
  </tr>
  <tr>
    <td>
      Every point $(\theta, \omega)$ in phase space has a velocity vector showing how angle and angular velocity evolve together. With damping, trajectories spiral inward toward the stable equilibrium $(0, 0)$.
    </td>
    <td>
      Forward Euler follows the local tangent vector for a fixed step $\Delta t$ before re-evaluating. Larger $\Delta t$ values overshoot the curved trajectory and introduce artificial energy drift.
    </td>
  </tr>
</table>

---

## Simulation Results & Animation Output

<table>
  <tr>
    <th width="55%">Euler vs. SciPy Across 3 Time Steps</th>
    <th width="45%">Real-Time Pendulum Animation</th>
  </tr>
  <tr>
    <td align="center">
      <img src="assets/euler_vs_scipy_comparison.png" alt="Euler vs SciPy Comparison Plot" width="100%" />
    </td>
    <td align="center">
      <img src="assets/damped_pendulum.gif" alt="Damped Pendulum Real-Time Animation" width="100%" />
    </td>
  </tr>
</table>

---

## What I Learned (6 Core Topics)

### 1. Pendulum Physics & Phase Space
A damped pendulum of mass $m$, rod length $L$, gravity $g = 9.81\text{ m/s}^2$, and linear viscous damping $b$ is governed by a **2nd-order nonlinear ODE**:

$$\frac{d^2\theta}{dt^2} + \frac{b}{m}\frac{d\theta}{dt} + \frac{g}{L}\sin(\theta) = 0$$

- **Key insight:** Numerical ODE solvers operate on **1st-order** systems of the form $\frac{d\mathbf{y}}{dt} = f(t, \mathbf{y})$.
- By defining the state vector $\mathbf{y} = [\theta, \omega]$ where $\omega = \frac{d\theta}{dt}$, the 2nd-order equation splits into two coupled 1st-order equations:

$$\frac{d\theta}{dt} = \omega, \qquad \frac{d\omega}{dt} = -\frac{b}{m}\omega - \frac{g}{L}\sin(\theta)$$

- **Phase space** plots $\omega$ against $\theta$: instead of watching one variable at a time, you see the full dynamical state spiraling inward to rest at $(0, 0)$ as damping dissipates energy.

---

### 2. Euler's Method & Numerical Integration from Scratch
Forward Euler advances the state from step $n$ to $n+1$ over a fixed step size $\Delta t$ assuming the derivative stays constant over the step:

$$\theta_{n+1} = \theta_n + \Delta t \cdot \omega_n$$
$$\omega_{n+1} = \omega_n + \Delta t \cdot \left(-\frac{b}{m}\omega_n - \frac{g}{L}\sin(\theta_n)\right)$$

- **Convergence:** Forward Euler has $O(\Delta t^2)$ local error per step and $O(\Delta t)$ global error over $[0, T]$. Halving $\Delta t$ cuts the error roughly in half.
- **Energy drift:** Because it always steps along the *start-of-interval* tangent, Forward Euler is **not energy-conserving**—at coarse time steps (like $\Delta t = 0.1\text{ s}$), it overshoots turning points and decays too slowly compared to the true physics.
- **Three time steps tested:** `dt = 0.1 s` (coarse, visible phase lag & overshoot), `dt = 0.02 s` (medium), and `dt = 0.005 s` (fine, closely matching SciPy).

---

### 3. NumPy for State Arrays & Vectorized Math
- **Time grids & preallocation:** `np.arange` and `np.linspace` build uniform time grids, while `np.zeros((n_dims, n_points))` preallocates the trajectory matrix before the loop.
- **Vectorized conversions:** `np.radians` converts initial angles cleanly, and `np.sin` / `np.cos` map the full angle array $\theta(t)$ into Cartesian coordinates $(x, y) = (L\sin\theta, -L\cos\theta)$ in one call.
- **Interpolation for fair animation comparison:** `np.interp` resamples the coarse Euler trajectory onto the 50 fps animation clock (`dt_frame = 0.02 s`) so both pendulums animate in sync.

---

### 4. SciPy `solve_ivp` as the Reference Solver
- `scipy.integrate.solve_ivp` expects the derivative function signature `fun(t, y, *args)` (time first, state vector second).
- Writing `pendulum_ode(t, state, params)` once in this signature allows **both** the custom Euler loop and `solve_ivp` to share the exact same physics model with zero duplicated equations.
- Using `method="RK45"` (5th-order Runge-Kutta) with `rtol=1e-9, atol=1e-9` and `t_eval=t_euler` gives an accurate benchmark at the exact timestamps needed to compute Max Absolute Error and RMSE.

---

### 5. Matplotlib `pyplot` for Multi-Panel Comparisons
- `plt.subplots(nrows=3, ncols=2, constrained_layout=True)` organizes all three time steps cleanly in one figure:
  - **Left column:** Angle $\theta(t)$ in degrees (SciPy solid blue vs. Euler dashed red) with max error in the subplot title.
  - **Right column:** Phase portrait ($\omega$ vs. $\theta$) highlighting how Euler's spiral converges toward SciPy's spiral as $\Delta t \to 0$.

---

### 6. Matplotlib `FuncAnimation` for Real-Time Motion
- **Coordinate mapping:** With the pivot at $(0, 0)$ and $\theta = 0$ straight down:
  $$x(t) = L\sin\theta(t), \qquad y(t) = -L\cos\theta(t)$$
- **Artist reuse:** Empty line objects (`rod_scipy`, `rod_euler`, `trail_scipy`, `curve_scipy`, `curve_euler`) are initialized once in `init()` and updated each frame via `.set_data(...)` in `update(frame_idx)` with `blit=True` for smooth 50 fps rendering.
- **Garbage-collection rule:** Keeping `ani = animation.FuncAnimation(...)` bound to a variable prevents Python from destroying the animation timer before `plt.show()` or `ani.save()` runs.

---

## Project Architecture & How Each Component / Library Is Used

```mermaid
flowchart LR
    P["pendulum_physics.py<br/>(PendulumParams, pendulum_ode,<br/>euler_integrate, angle_to_cartesian)"]
    C["compare_euler_scipy.py<br/>(3-dt comparison + error metrics)"]
    A["animate_pendulum.py<br/>(50 fps FuncAnimation + GIF export)"]
    O1["assets/euler_vs_scipy_comparison.png"]
    O2["assets/damped_pendulum.gif"]

    P --> C
    P --> A
    C --> O1
    A --> O2
```

### Libraries & Tools Used

| Library / Module | Role in This Project | Specific Functions / Classes Used |
| :--- | :--- | :--- |
| **NumPy** | Numerical arrays, trig math, error calculations, and resampling | `np.array`, `np.zeros`, `np.arange`, `np.linspace`, `np.sin`, `np.cos`, `np.radians`, `np.degrees`, `np.interp`, `np.max`, `np.mean`, `np.sqrt` |
| **SciPy** | High-accuracy ODE reference integrator (`RK45`) | `scipy.integrate.solve_ivp` (`t_span`, `t_eval`, `args`, `rtol`, `atol`) |
| **Matplotlib (`pyplot`)** | Figure layout, $\theta(t)$ plots, phase portraits, and PNG export | `plt.subplots`, `ax.plot`, `ax.set_aspect`, `ax.grid`, `ax.legend`, `fig.savefig`, `plt.show` |
| **Matplotlib (`animation`)** | Frame-by-frame pendulum animation and GIF export | `matplotlib.animation.FuncAnimation`, `ani.save(..., writer="pillow")` |
| **Python Standard Library** | Clean configuration, rolling trails, paths, and CLI flags | `dataclasses.dataclass`, `collections.deque`, `pathlib.Path`, `argparse.ArgumentParser` |

### Repository Files

| File | Purpose |
| :--- | :--- |
| [`pendulum_physics.py`](pendulum_physics.py) | Defines `PendulumParams` (`g=9.81, L=1.0, m=1.0, b=0.35`), `pendulum_ode`, custom `euler_integrate`, and `angle_to_cartesian`. |
| [`compare_euler_scipy.py`](compare_euler_scipy.py) | Runs custom Euler vs. `solve_ivp` for `dt = 0.1, 0.02, 0.005` s, prints Max Error & RMSE, and saves `assets/euler_vs_scipy_comparison.png`. |
| [`animate_pendulum.py`](animate_pendulum.py) | Animates SciPy (`RK45`) vs. coarse Euler (`dt = 0.08 s`) side-by-side with a fading motion trail and live $\theta(t)$ curve (`--save` exports `assets/damped_pendulum.gif`). |
| [`Damped_Pendulum_Study_Guide.docx`](Damped_Pendulum_Study_Guide.docx) | Printable Word study guide containing the math derivations, study links, and submission checklist. |
| [`requirements.txt`](requirements.txt) | Python dependencies (`numpy`, `scipy`, `matplotlib`). |

---

## Assets Folder (Files to Add)

Place your media files inside the `assets/` folder in the repository root using these exact filenames so every image and looping animation in this `README.md` renders properly:

| Exact Path in Repo | What It Should Be | Source |
| :--- | :--- | :--- |
| `assets/pendulum_phase_space.gif` | Looping clip showing the pendulum phase-space vector field / spiral | Clipped from [3B1B DE1](https://www.youtube.com/watch?v=p_di4Zn4wz4) |
| `assets/euler_method_3b1b.gif` | Looping clip showing Euler's method tangent stepping | Clipped from [3B1B DE1](https://www.youtube.com/watch?v=p_di4Zn4wz4) |
| `assets/euler_vs_scipy_comparison.png` | Generated 3-time-step comparison plot | Auto-saved by `python compare_euler_scipy.py` |
| `assets/damped_pendulum.gif` | Generated real-time pendulum animation | Auto-saved by `python animate_pendulum.py --save` |

<details>
<summary>Optional: How to convert clipped MP4 segments from 3B1B into crisp looping GIFs using ffmpeg</summary>

```bash
# Convert MP4 clip -> smooth, palette-optimized looping GIF (15 fps, 640px wide)
ffmpeg -i clip.mp4 -vf "fps=15,scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" -loop 0 assets/pendulum_phase_space.gif
```

*(Setting `-loop 0` embeds infinite looping directly into the GIF file.)*

</details>

---

## Quick Start

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the 3-time-step Euler vs. SciPy comparison plot
python compare_euler_scipy.py

# 4. Run the real-time pendulum animation (or add --save to export a GIF)
python animate_pendulum.py
python animate_pendulum.py --save
```

---

## Study Resources

- **Physics & Phase Space:** [3Blue1Brown — Differential equations, a tourist's guide (DE1)](https://www.youtube.com/watch?v=p_di4Zn4wz4)
- **Euler's Method:** [Khan Academy — Differential Equations](https://www.khanacademy.org/math/differential-equations)
- **NumPy:** [NumPy Quickstart Tutorial](https://numpy.org/doc/stable/user/quickstart.html)
- **SciPy ODE Solver:** [SciPy `solve_ivp` Official Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)
- **Matplotlib Plotting:** [Matplotlib Pyplot Tutorial](https://matplotlib.org/stable/tutorials/introductory/pyplot.html) & [Pyplot API](https://matplotlib.org/stable/api/pyplot_summary.html)
- **Matplotlib Animation:** [Matplotlib Animations Guide](https://matplotlib.org/stable/users/explain/animations.html), [`FuncAnimation` API](https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.FuncAnimation.html), & [Double Pendulum Gallery Example](https://matplotlib.org/stable/gallery/animation/double_pendulum.html)
