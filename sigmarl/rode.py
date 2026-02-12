import numpy as np
from typing import Callable, Tuple
from types import SimpleNamespace
import matplotlib.pyplot as plt
import torch

from sigmarl.constants import AGENTS


class RODEFilter:
    """
    RODE-based safety filter with the same call style as the CBF-QP controller.
    It uses the RODE CBF logic to correct the RL action in-place in the tensordict.
    """

    def __init__(
        self,
        env=None,
        env_idx: int = None,
        agent_idx: int = None,
        **kwargs,
    ):
        self.env = env
        self.env_idx = env_idx
        self.agent_idx = agent_idx
        self.parameters = self.env.base_env.scenario_name.parameters
        self.device = self.parameters.device

        self.num_fail = 0
        self.time_pseudo_dis = 0.0

        # RODE parameters (defaults follow rode.py main)
        self.filter = kwargs.pop("filter", "on")
        self.kappa = kwargs.pop("kappa", 10.0)
        self.b = kwargs.pop("b", 0.0)
        self.alpha = kwargs.pop("alpha", None)
        if self.alpha is None:
            self.alpha = lambda h: h

        self.use_heading_plus_steer = kwargs.pop("use_heading_plus_steer", True)
        self.eps = kwargs.pop("eps", 1e-6)

        self.par = SimpleNamespace(
            kappa=self.kappa,
            b=self.b,
            alpha=self.alpha,
        )

    def _wrap_to_pi(self, angle: float) -> float:
        return float(np.arctan2(np.sin(angle), np.cos(angle)))

    def _desired_velocity_from_action(self, speed: float, steer: float, heading: float):
        theta = heading + steer if self.use_heading_plus_steer else heading
        return np.array([speed * np.cos(theta), speed * np.sin(theta)], dtype=float)

    def _apply_rode_filter(self, x: np.ndarray, u_d: np.ndarray) -> np.ndarray:
        if self.filter == "off":
            return u_d

        h, gradh = CBF(x, self.par)
        f, g = sys(0.0, x)

        Lfh = float(gradh @ f)
        Lgh = gradh @ g

        denom = float(Lgh @ Lgh)
        if denom <= 0.0 or not np.isfinite(denom):
            self.num_fail += 1
            return u_d

        corr = max(0.0, -Lfh - float(Lgh @ u_d) - self.alpha(h))
        u = u_d + corr * (Lgh / denom)
        return u

    def solve_decentralized_cbf_qp(self, tensordict):
        # Read current observation and RL action
        cbf_obs = tensordict[("agents", "info", "cbf_observation")]
        state_agent = cbf_obs[self.env_idx, self.agent_idx]

        pos = state_agent[0:2].detach().cpu().numpy()
        heading = float(state_agent[2].item())

        rl_action = tensordict[("agents", "action")][self.env_idx, self.agent_idx].clone()
        speed = float(rl_action[0].item())
        steer = float(rl_action[1].item())

        # Ensure nominal_action exists and store it
        if "nominal_action" not in tensordict[("agents", "info")].keys():
            nominal_action = torch.zeros_like(tensordict[("agents", "action")])
            tensordict[("agents", "info")].set("nominal_action", nominal_action)

        tensordict[("agents", "info", "nominal_action")][
            self.env_idx, self.agent_idx
        ] = rl_action

        # Desired velocity from RL action
        u_d = self._desired_velocity_from_action(speed, steer, heading)

        # Apply RODE filter in position space
        u_safe = self._apply_rode_filter(pos, u_d)

        # Convert back to speed/steering
        speed_safe = float(np.linalg.norm(u_safe))
        if speed_safe < self.eps:
            steer_safe = 0.0
        else:
            desired_heading = float(np.arctan2(u_safe[1], u_safe[0]))
            steer_safe = self._wrap_to_pi(desired_heading - heading)

        speed_safe = float(
            np.clip(speed_safe, AGENTS["min_speed"], AGENTS["max_speed"])
        )
        steer_safe = float(
            np.clip(steer_safe, AGENTS["min_steering"], AGENTS["max_steering"])
        )

        safe_action = torch.tensor(
            [speed_safe, steer_safe],
            dtype=rl_action.dtype,
            device=rl_action.device,
        )

        tensordict[("agents", "action")][self.env_idx, self.agent_idx] = safe_action

def sys(t: float, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    MATLAB:
      function [f,g] = sys(~,~)
          f = [0;0];
          g = eye(2);
      end
    """
    f = np.array([0.0, 0.0])            # shape (2,)
    g = np.eye(2)                       # shape (2,2)
    return f, g


def rhs(t: float, x: np.ndarray, par) -> np.ndarray:
    """
    MATLAB:
      function dxdt = rhs(x,par)
          [f,g] = sys(x,par);
          u = k(x,par);
          dxdt = f+g*u;
      end

    SciPy solve_ivp calls rhs(t, x), so we include t first.
    """
    f, g = sys(t, x)
    u, _, _ = k(x, par)              
    dxdt = f + g @ u                    # matrix-vector product
    return dxdt


def kd(x: np.ndarray, par) -> np.ndarray:
    """
    Desired controller (MATLAB kd):
      ud = Kp*(xgoal - x)
      saturate to ||ud|| <= umax
    """
    ud = par.Kp * (par.xgoal - x)

    n = np.linalg.norm(ud)
    if n > par.umax and n > 0.0:
        ud = (ud / n) * par.umax

    return ud


def CBFs(x: np.ndarray, par):
    """
    Returns:
        hi      -> shape (8,)
        gradhi  -> shape (8, 2)
    """
    xo = np.array([4.0, 5.0])

    # ----- Individual CBF values -----
    hi = np.array([
        np.array([1.0, 0.0]) @ x - 3.75,
        np.array([-1.0, 0.0]) @ x + 4.25,
        np.array([1.0, 0.0]) @ x - 6.75,
        np.array([-1.0, 0.0]) @ x + 7.25,
        np.array([-1.0, -1.0]) @ x + 9.75,
        np.array([1.0, 1.0]) @ x - 9.0,
        np.linalg.norm(x - xo) - 1.0,
        1.5 - np.linalg.norm(x - xo),
    ])

    # ----- Gradients -----
    gradhi = np.array([
        [1.0, 0.0],
        [-1.0, 0.0],
        [1.0, 0.0],
        [-1.0, 0.0],
        [-1.0, -1.0],
        [1.0, 1.0],
        [0.0, 0.0],  # placeholder
        [0.0, 0.0],  # placeholder
    ])

    v = x - xo
    nv = np.linalg.norm(v)

    if nv > 0.0:
        grad_norm = v / nv
    else:
        grad_norm = np.array([0.0, 0.0])

    gradhi[6, :] = grad_norm
    gradhi[7, :] = -grad_norm

    return hi, gradhi

def rsum(hi: np.ndarray) -> float:
    """
    MATLAB:
      h = 1/sum(1./hi);
    """
    return 1.0 / np.sum(1.0 / hi)

def gradrsum(hi: np.ndarray, gradhi: np.ndarray):
    """
    MATLAB:
      h = rsum(hi);
      gradh = (h^2./hi.^2).'*gradhi;

    Returns:
      h     -> float
      gradh -> shape (2,)
    """
    h = rsum(hi)
    w = (h * h) / (hi * hi)      # shape (m,)
    gradh = w @ gradhi           # (m,) @ (m,2) -> (2,)
    return h, gradh


def hlogic(hi: np.ndarray, combine_type: str) -> float:
    """
    MATLAB:
      if strcmp(type,'smooth')
          h_or=@sum;
          h_and=@rsum;
      else
          h_or=@max;
          h_and=@min;
      end

      Nr = length(hi)/2;
      for kr=1:Nr
          hr(kr) = h_and(hi(kr*2-1:kr*2));
      end
      h = h_or(hr);
    """
    if combine_type == "smooth":
        h_or = np.sum      # OR across roads
        h_and = rsum       # AND within each road pair
    else:
        h_or = np.max
        h_and = np.min

    Nr = hi.size // 2
    hr = np.empty(Nr, dtype=float)

    for kr in range(Nr):
        pair = hi[2 * kr : 2 * kr + 2]   # (hi1, hi2) for road kr
        hr[kr] = h_and(pair)

    return float(h_or(hr))

def gradhlogic(hi: np.ndarray, gradhi: np.ndarray, combine_type: str):
    """
    Returns:
        h      -> float
        gradh  -> shape (2,)
    """
    h = hlogic(hi, combine_type)

    # ----- Smooth case -----
    if combine_type == "smooth":
        Nr = hi.size // 2
        gradhr = np.empty((Nr, 2), dtype=float)

        for kr in range(Nr):
            pair_hi = hi[2 * kr : 2 * kr + 2]
            pair_grad = gradhi[2 * kr : 2 * kr + 2, :]
            _, gradhr[kr, :] = gradrsum(pair_hi, pair_grad)

        gradh = np.sum(gradhr, axis=0)
        return h, gradh

    # ----- Nonsmooth case -----
    idx = np.where(hi == h)[0][0]
    gradh = gradhi[idx, :]
    return h, gradh

def CBF(x: np.ndarray, par):
    """
    Returns:
        h     -> float
        gradh -> shape (2,)
    """
    hi, gradhi = CBFs(x, par)

    # --- Nonsmooth limit: use min/max logic directly ---
    if np.isinf(par.kappa):
        h, gradh = gradhlogic(hi, gradhi, "nonsmooth")
        return float(h), gradh

    # --- Smooth combination using exponentials ---
    Hi = np.exp(par.kappa * hi)                          # shape (8,)
    gradHi = (par.kappa * Hi)[:, None] * gradhi          # shape (8,2)

    H, gradH = gradhlogic(Hi, gradHi, "smooth")

    # map back from H to h
    h = np.log(H) / par.kappa - par.b / par.kappa
    gradh = gradH / (par.kappa * H)

    return float(h), gradh


import numpy as np

def k(x: np.ndarray, par):
    """
    Returns:
        u  -> shape (2,)
        ud -> shape (2,)
        h  -> float
    """
    # desired controller
    ud = kd(x, par)

    # safety filter OFF
    if par.filter == "off":
        h, _ = CBF(x, par)
        u = ud.copy()
        return u, ud, float(h)

    # safety filter ON
    h, gradh = CBF(x, par)
    f, g = sys(0.0, x)                 # f shape (2,), g shape (2,2)

    # Lie derivatives
    Lfh = float(gradh @ f)             # scalar
    Lgh = gradh @ g                    # shape (2,)  (row vector times matrix)

    # correction term
    denom = float(Lgh @ Lgh)           # scalar = Lgh*Lgh'
    if denom <= 0.0:
        # cannot correct (degenerate), fall back to desired
        u = ud.copy()
        return u, ud, float(h)

    corr = max(0.0, -Lfh - float(Lgh @ ud) - par.alpha(h))
    u = ud + corr * (Lgh / denom)

    return u, ud, float(h)

def PlotFinalize(axislabels, axislimits):
    """
    axislabels: list/tuple like [xlabel, ylabel] or [xlabel, ylabel, zlabel]
    axislimits: [xmin, xmax, ymin, ymax] (2D) or [xmin, xmax, ymin, ymax, zmin, zmax] (3D)
    """
    ax = plt.gca()

    # Axis limits
    ax.axis(axislimits)

    # Aspect ratio (MATLAB pbaspect([1,1,1]) equivalent for 2D)
    ax.set_aspect("equal", adjustable="box")

    # Labels (MATLAB used LaTeX interpreter)
    ax.set_xlabel(axislabels[0])
    ax.set_ylabel(axislabels[1])
    if len(axislabels) > 2:
        ax.set_zlabel(axislabels[2])

    # Tick label size (MATLAB set(gca,'FontSize',12))
    ax.tick_params(labelsize=12)

    # Legend formatting + turn off if empty
    leg = ax.get_legend()
    if leg is None:
        return
    if len(leg.get_texts()) == 0:
        leg.remove()
    else:
        leg.set_fontsize(14)

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def main():
    # ----------------------------
    # Problem setup (par)
    # ----------------------------
    class Par:  # minimal "struct-like" container
        pass

    par = Par()
    par.xgoal = np.array([4.0, 8.0])
    par.Kp = 0.5
    par.umax = 1.0

    par.filter = "on"           # "on" or "off"
    par.kappa = 10.0            # np.inf for nonsmooth limit
    par.b = 0.0
    par.alpha = lambda h: h

    # ----------------------------
    # Simulation settings
    # ----------------------------
    t0 = 0.0
    tend = 15.0
    dt = 0.01
    t = np.arange(t0, tend + dt, dt)

    x0 = np.array([7.0, 0.0])

    # ----------------------------
    # Plot settings
    # ----------------------------
    It = [t0, tend];   Lt = r"time, $t$ (s)"
    Ix1 = [0, 8];      Lx1 = r"position, $x_1$ (m)"
    Ix2 = [0, 8];      Lx2 = r"position, $x_2$ (m)"
    Ih = [-1, 1];      Lh  = r"CBF, $h$ (m)"
    Iu = [-1, 1];      Lu  = r"input, $u$ (m/s)"

    purple    = np.array([170, 0, 170]) / 256.0
    orange    = np.array([255, 170, 0]) / 256.0
    black     = np.array([0, 0, 0]) / 256.0
    blue      = np.array([0, 0, 1]) / 1.0
    darkgreen = np.array([0, 170, 0]) / 256.0
    darkred   = np.array([230, 0, 0]) / 256.0

    # ----------------------------
    # Animation settings
    # ----------------------------
    animate = True
    Nt = 10  # one out of Nt frames

    # ----------------------------
    # Simulate system with solve_ivp
    # ----------------------------
    sol = solve_ivp(
        fun=lambda tt, xx: rhs(tt, xx, par),
        t_span=(t0, tend),
        y0=x0,
        t_eval=t,
        rtol=1e-6,
        atol=1e-9,
        method="RK45",
    )

    x = sol.y  # shape (2, len(t))

    # ----------------------------
    # Evaluate solution: u, ud, h, hi, hc
    # ----------------------------
    u = np.zeros_like(x)
    ud = np.zeros_like(x)
    h = np.zeros(t.size)
    hi = np.zeros((8, t.size))

    for kt in range(t.size):
        u[:, kt], ud[:, kt], h[kt] = k(x[:, kt], par)
        hi[:, kt], _ = CBFs(x[:, kt], par)

    # nonsmooth combined CBF for reference: hc[kt] = hlogic(hi[:,kt],'nonsmooth')
    hc = np.array([hlogic(hi[:, kt], "nonsmooth") for kt in range(t.size)])

    # ----------------------------
    # Evaluate superlevel sets on grid
    # ----------------------------
    xx1, xx2 = np.meshgrid(
        np.linspace(Ix1[0], Ix1[1], 201),
        np.linspace(Ix2[0], Ix2[1], 201),
    )

    hhc = np.zeros_like(xx1)
    hh = np.zeros_like(xx1)

    for i in range(xx1.shape[0]):
        for j in range(xx1.shape[1]):
            xij = np.array([xx1[i, j], xx2[i, j]])
            hhc[i, j] = hlogic(CBFs(xij, par)[0], "nonsmooth")
            hh[i, j] = CBF(xij, par)[0]

    # ----------------------------
    # Plot results (3 subplots like MATLAB)
    # ----------------------------
    plt.figure(5)
    plt.clf()

    # Trajectory subplot (left, spanning rows)
    ax1 = plt.subplot(2, 2, (1, 3))
    ax1.plot(x0[0], x0[1], ".", color=blue, markersize=20, label="Start")
    ax1.plot(par.xgoal[0], par.xgoal[1], ".", color=darkgreen, markersize=20, label="Goal")
    ax1.contour(xx1, xx2, hhc, levels=[0], colors=[black], linewidths=2)
    ax1.contour(xx1, xx2, hh,  levels=[0], colors=[darkred], linewidths=2)
    ax1.plot(x[0, :], x[1, :], color=purple, linewidth=2)
    PlotFinalize([Lx1, Lx2], [Ix1[0], Ix1[1], Ix2[0], Ix2[1]])
    ax1.legend(loc="lower left")

    # CBF subplot (top-right)
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(It, [0, 0], color="k", linewidth=1)
    ax2.plot(t, hi.T, "--", color=black, linewidth=1)  # individual CBFs
    ax2.plot(t, hc, color=black, linewidth=2, label=r"$h_{\rm c}$")
    ax2.plot(t, h,  color=darkred, linewidth=2, label=r"$h$")
    PlotFinalize([Lt, Lh], [It[0], It[1], Ih[0], Ih[1]])
    ax2.set_aspect(2.0 / 1.0, adjustable="box")

    # Control input subplot (bottom-right)
    ax3 = plt.subplot(2, 2, 4)
    ax3.plot(t, ud[0, :], color=darkgreen, linewidth=2, label=r"$u_{1,{\rm d}}$")
    ax3.plot(t, ud[1, :], color=orange,    linewidth=2, label=r"$u_{2,{\rm d}}$")
    ax3.plot(t, u[0, :],  color=darkred,   linewidth=2, label=r"$u_1$")
    ax3.plot(t, u[1, :],  color=purple,    linewidth=2, label=r"$u_2$")
    PlotFinalize([Lt, Lu], [It[0], It[1], Iu[0], Iu[1]])
    ax3.set_aspect(2.0 / 1.0, adjustable="box")

    plt.tight_layout()

    # ----------------------------
    # Animate motion (crude animation like MATLAB loop)
    # ----------------------------
    if animate:
        plt.figure(6)
        plt.clf()
        for kt in range(0, t.size, Nt):
            plt.cla()

            plt.plot(x0[0], x0[1], ".", color=blue, markersize=20, label="Start")
            plt.plot(par.xgoal[0], par.xgoal[1], ".", color=darkgreen, markersize=20, label="Goal")

            plt.contour(xx1, xx2, hhc, levels=[0], colors=[black], linewidths=2)
            plt.contour(xx1, xx2, hh,  levels=[0], colors=[darkred], linewidths=2)

            plt.plot(x[0, :kt+1], x[1, :kt+1], color=purple, linewidth=2)
            plt.plot(x[0, kt], x[1, kt], ".", color=purple, markersize=20)

            PlotFinalize([Lx1, Lx2], [Ix1[0], Ix1[1], Ix2[0], Ix2[1]])
            plt.legend(loc="lower left")

            # matches MATLAB's "pause(Nt*dt - T)" idea; plt.pause runs GUI loop :contentReference[oaicite:2]{index=2}
            plt.pause(Nt * dt)

    plt.show()


# If you want the script to run when executed directly:
if __name__ == "__main__":
    main()
