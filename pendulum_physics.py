import numpy as np

class PendulumParams:
    #parameters for a damped simple pendulum

    def __init__(self, g=9.81, L=1.0, m=1.0, b=0.35):
        self.g = float(g)  # Gravitational acceleration
        self.L = float(L)  # Pendulum rod length
        self.m = float(m)  # Bob mass
        self.b = float(b)  # Damping coefficient


def pendulum_ode(t, state, params):
    """The damped pendulum ODE as a 1st-order system.

    d(theta)/dt = omega
    d(omega)/dt = -(b/m) * omega - (g/L) * sin(theta)
    """
    theta, omega = state
    dtheta_dt = omega
    domega_dt = -(params.b / params.m) * omega - (params.g / params.L) * np.sin(theta)
    return np.array([dtheta_dt, domega_dt], dtype=float)


def euler_integrate(ode_func, t_span, y0, dt, *args):
    """Integrating an ODE system dy/dt = ode_func(t, y, *args) using Forward Euler."""
    
    if dt <= 0:  #Check for positive step size for forward euler
        raise ValueError("Time step must be positive.")

    t_start, t_end = float(t_span[0]), float(t_span[1])
    if t_end <= t_start:  #endinf time should be greater for positive step size
        raise ValueError("t_end must be greater than t_start.")

    n_steps = int(np.floor((t_end - t_start) / dt + 1e-12))   #total steps of dt size available
    t = t_start + np.arange(n_steps + 1, dtype=float) * dt    #evaluating t for each step
    t[-1] = min(t[-1], t_end)   #last step shouldn't be larger than our domain

    y0_arr = np.asarray(y0, dtype=float)
    y = np.zeros((len(y0_arr), len(t)), dtype=float)
    y[:, 0] = y0_arr

    for i in range(n_steps):   #loop to evaluate values for all steps
        step_dt = t[i + 1] - t[i]
        slope = np.asarray(ode_func(t[i], y[:, i], *args), dtype=float)
        y[:, i + 1] = y[:, i] + step_dt * slope    #euler forward step formula

    return t, y


def angle_to_cartesian(theta, length):
    """Convert pendulum angle 0 to (x, y) coordinates."""
    x = length * np.sin(theta)
    y = -length * np.cos(theta)
    return x, y