# Damped Pendulum Simulation & Animation

A from-scratch Python numerical simulation and real-time animation of a **nonlinear damped simple pendulum**. This project implements a custom **Forward Euler** integrator, compares its accuracy and phase-space behavior against **SciPy's `solve_ivp`** across three time steps, and animates the physical motion alongside the $\theta(t)$ trajectory using **Matplotlib**.

---
---

## What I Learned

### 1. Pendulum Physics & Phase Space
A damped pendulum of mass $m$, rod length $L$, gravity $g = 9.81\text{ m/s}^2$, and linear viscous damping $b$ is governed by a **2nd-order nonlinear ODE**:

$$\frac{d^2\theta}{dt^2} + \frac{b}{m}\frac{d\theta}{dt} + \frac{g}{L}\sin(\theta) = 0$$

- Numerical ODE solvers operate on **1st-order** systems of the form $\frac{d\mathbf{y}}{dt} = f(t, \mathbf{y})$.
- By defining the state vector $\mathbf{y} = [\theta, \omega]$ where $\omega = \frac{d\theta}{dt}$, the 2nd-order equation splits into two coupled 1st-order equations:

$$\frac{d\theta}{dt} = \omega, \qquad \frac{d\omega}{dt} = -\frac{b}{m}\omega - \frac{g}{L}\sin(\theta)$$

- **Phase space** plots $\omega$ against $\theta$: instead of watching one variable at a time, you see the full dynamical state spiraling inward to rest at $(0, 0)$ as damping dissipates energy.

---

### 2. Euler's Method & Numerical Integration from Scratch
Forward Euler advances the state from step $n$ to $n+1$ over a fixed step size $\Delta t$ assuming the derivative stays constant over the step:

Consider

$$\frac{dy}{dx} = f(x, y), \quad y(x_0) = y_0$$

whose exact solution is $y = g(x)$.

Given a step size $\Delta x > 0$ defining the grid points $x_k = x_0 + k\,\Delta x$ for $k = 1, 2, 3, \dots$, let $y_k \approx g(x_k)$ denote the numerical approximation of the solution at $x_k$. Given the known approximation $y_{k-1}$ at $x_{k-1}$, the **Forward Euler** method approximates $g(x_k)$ as:

$$y_k = y_{k-1} + \Delta x \cdot f(x_{k-1},\, y_{k-1})$$

where:
- $y_k \approx g(x_k)$ is the estimated value of the solution curve at $x_k$,
- $y_{k-1} \approx g(x_{k-1})$ is the known value from the previous step,
- $f(x_{k-1}, y_{k-1}) \approx g'(x_{k-1})$ is the slope (tangent) of the solution curve evaluated at the start of the interval $[x_{k-1}, x_k]$, and
- $\Delta x = x_k - x_{k-1}$ is the step size.

Using this we get,
$$\theta_{n+1} = \theta_n + \Delta t \cdot \omega_n$$
Differentiating this we get,
$$\omega_{n+1} = \omega_n + \Delta t \cdot \left(-\frac{b}{m}\omega_n - \frac{g}{L}\sin(\theta_n)\right)$$

- Because it always steps along the *start-of-interval* tangent, Forward Euler is **not energy-conserving**—at coarse time steps (like $\Delta t = 0.1\text{ s}$), it overshoots turning points and decays too slowly compared to the true physics.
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
---

## Visual Intuition

Both animations below are adapted from *3Blue1Brown* visual introduction to ordinary differential equations ([*Differential equations, a tourist's guide | DE1*](https://www.youtube.com/watch?v=p_di4Zn4wz4)):

<table>
  <tr>
    <th width="50%">1. Pendulum Phase Space</th>
    <th width="50%">2. Euler's Method Stepping</th>
  </tr>
  <tr>
    <td align="center">
      <img src="assets/pend-phase-small.gif" alt="3Blue1Brown Pendulum Phase Space Animation" width="100%" />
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

### Libraries & Tools Used

| Library / Module | Role in This Project | Specific Functions / Classes Used |
| :--- | :--- | :--- |
| **NumPy** | Numerical arrays, trig math, error calculations, and resampling | `np.array`, `np.zeros`, `np.arange`, `np.linspace`, `np.sin`, `np.cos`, `np.radians`, `np.degrees`, `np.interp`, `np.max`, `np.mean`, `np.sqrt` |
| **SciPy** | High-accuracy ODE reference integrator (`RK45`) | `scipy.integrate.solve_ivp` (`t_span`, `t_eval`, `args`, `rtol`, `atol`) |
| **Matplotlib (`pyplot`)** | Figure layout, $\theta(t)$ plots, phase portraits, and PNG export | `plt.subplots`, `ax.plot`, `ax.set_aspect`, `ax.grid`, `ax.legend`, `fig.savefig`, `plt.show` |
| **Matplotlib (`animation`)** | Frame-by-frame pendulum animation and GIF export | `matplotlib.animation.FuncAnimation`, `ani.save(..., writer="pillow")` |

### Repo Files

| File | Purpose |
| :--- | :--- |
| [`pendulum_physics.py`](pendulum_physics.py) | Defines `PendulumParams` (`g=9.81, L=1.0, m=1.0, b=0.35`), `pendulum_ode`, custom `euler_integrate`, and `angle_to_cartesian`. |
| [`compare_euler_scipy.py`](compare_euler_scipy.py) | Runs custom Euler vs. `solve_ivp` for `dt = 0.1, 0.02, 0.005` s, prints Max Error & RMSE, and saves `assets/euler_vs_scipy_comparison.png`. |
| [`animate_pendulum.py`](animate_pendulum.py) | Animates SciPy (`RK45`) vs. coarse Euler (`dt = 0.08 s`) side-by-side with a fading motion trail and live $\theta(t)$ curve (`--save` exports `assets/damped_pendulum.gif`). |
| [`Damped_Pendulum_Study_Guide.docx`](Damped_Pendulum_Study_Guide.docx) | Printable Word study guide containing the math derivations, study links, and submission checklist. |

---

## Study Resources

- **Physics & Phase Space:** [3Blue1Brown — Differential equations, a tourist's guide (DE1)](https://www.youtube.com/watch?v=p_di4Zn4wz4)
- **Euler's Method:** [Khan Academy — Differential Equations](https://www.khanacademy.org/math/differential-equations)
- **NumPy:** [NumPy Quickstart Tutorial](https://numpy.org/doc/stable/user/quickstart.html)
- **SciPy ODE Solver:** [SciPy `solve_ivp` Official Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)
- **Matplotlib Plotting:** [Matplotlib Pyplot Tutorial](https://matplotlib.org/stable/tutorials/introductory/pyplot.html) & [Pyplot API](https://matplotlib.org/stable/api/pyplot_summary.html)
- **Matplotlib Animation:** [Matplotlib Animations Guide](https://matplotlib.org/stable/users/explain/animations.html), [`FuncAnimation` API](https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.FuncAnimation.html), & [Double Pendulum Gallery Example](https://matplotlib.org/stable/gallery/animation/double_pendulum.html)
