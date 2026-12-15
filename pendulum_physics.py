"""Shared physics model and numerical integrators for the damped pendulum."""

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np


@dataclass(frozen=True)
class PendulumParams:
    """Physical parameters for a damped simple pendulum."""

    g: float = 9.81  # Gravitational acceleration (m/s^2)
    L: float = 1.0   # Pendulum rod length (m)
    m: float = 1.0   # Bob mass (kg)
    b: float = 0.35  # Linear viscous damping coefficient (kg/s)


def pendulum_ode(
    t: float,
    state: np.ndarray | list[float],
    params: PendulumParams,
) -> np.ndarray:
    """Right-hand side of the damped pendulum ODE as a 1st-order system.

    The 2nd-order equation:
        d^2(theta)/dt^2 + (b/m) * d(theta)/dt + (g/L) * sin(theta) = 0

    is rewritten using state = [theta, omega] where omega = d(theta)/dt:
        d(theta)/dt = omega
        d(omega)/dt = -(b/m) * omega - (g/L) * sin(theta)
    """
    _ = t  # Time-independent autonomous system
    theta, omega = state
    dtheta_dt = omega
    domega_dt = -(params.b / params.m) * omega - (params.g / params.L) * np.sin(theta)
    return np.array([dtheta_dt, domega_dt], dtype=float)


def euler_integrate(
    ode_func: Callable[..., np.ndarray],
    t_span: Tuple[float, float],
    y0: np.ndarray | list[float],
    dt: float,
    *args: object,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate an ODE system dy/dt = ode_func(t, y, *args) using Forward Euler.

    Parameters
    ----------
    ode_func : callable
        Derivative function with signature ode_func(t, y, *args).
    t_span : tuple of (t_start, t_end)
        Start and end time of the integration.
    y0 : array_like
        Initial state vector at t_start.
    dt : float
        Fixed time step size (> 0).
    *args : tuple
        Extra arguments forwarded to ode_func.

    Returns
    -------
    t : np.ndarray, shape (n_points,)
        Time grid from t_start up to <= t_end.
    y : np.ndarray, shape (n_dims, n_points)
        State trajectory matching scipy.integrate.solve_ivp's sol.y shape.
    """
    if dt <= 0:
        raise ValueError("Time step dt must be positive.")

    t_start, t_end = float(t_span[0]), float(t_span[1])
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start.")

    n_steps = int(np.floor((t_end - t_start) / dt + 1e-12))
    t = t_start + np.arange(n_steps + 1, dtype=float) * dt
    # Guard against floating-point overshoot past t_end
    t[-1] = min(t[-1], t_end)

    y0_arr = np.asarray(y0, dtype=float)
    y = np.zeros((len(y0_arr), len(t)), dtype=float)
    y[:, 0] = y0_arr

    for i in range(n_steps):
        step_dt = t[i + 1] - t[i]
        slope = np.asarray(ode_func(t[i], y[:, i], *args), dtype=float)
        y[:, i + 1] = y[:, i] + step_dt * slope

    return t, y


def angle_to_cartesian(
    theta: np.ndarray | float,
    length: float,
) -> Tuple[np.ndarray | float, np.ndarray | float]:
    """Convert pendulum angle (0 = straight down) to (x, y) coordinates."""
    x = length * np.sin(theta)
    y = -length * np.cos(theta)
    return x, y
