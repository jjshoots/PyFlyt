"""Part 1 addenda: yaw-torque range at Fz=W, tilt=0; (c) with the u range a rate-setpoint policy can reach."""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import linprog, minimize

sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/screen")
from common import geometry, make_env, saturate  # noqa: E402

P1 = "/private/tmp/claude-501/s/325235656535/scratchpad/screen/part1.json"
res = json.load(open(P1))
env = make_env("HEX_X", mode=0, faults=False)
env.reset(seed=0)
pos, A, M, W, d = geometry(env)
n = 6
out = {}
# (b') at Fz=W, tx=ty=0, pwm in [0,cap]: range of tau_z  (static hover needs 0 strictly inside)
for cap in (0.8, 1.0):
    for lost in range(n):
        alive = [j for j in range(n) if j != lost]
        Aa = A[:, alive]
        rng = []
        for s in (1, -1):
            lp = linprog(s * Aa[3], A_eq=Aa[[0, 1, 2]], b_eq=[W, 0, 0], bounds=[(0, cap**2)] * 5, method="highs")
            rng.append(s * lp.fun if lp.success else None)
        out[f"cap{cap}_lost{lost}"] = dict(tau_z_min_Nm=rng[0], tau_z_max_Nm=rng[1])
res["b2_tau_z_range_at_hover_wrench"] = out
print("(b2)", json.dumps(out, indent=0))

# (c') the u a rate-setpoint policy can reach in steady state: ang_vel PID is P-dominant
kp = np.array(d.controller.config.ang_vel.kp)
ki = np.array(d.controller.config.ang_vel.ki)
print("ang_vel kp", kp, "ki", ki, "lim", d.controller.config.ang_vel.lim)
urp_max = float(kp[0] * np.pi)  # |setpoint|<=pi, body roll/pitch rate ~0 at steady spin
tmax = np.abs(A[1:3]).max()
c2 = {"u_roll_pitch_reachable_by_setpoint_at_zero_rate": urp_max,
      "integral_contribution_roll_after_10s_at_err_pi": float(ki[0] * np.pi * 10)}


def wrench(u, lost):
    pwm = saturate((M @ u)[None], d.config.pwm_floor)[0]
    w = pwm**2
    w[lost] = 0
    return A @ w


for lost in range(n):
    # min ||u_rp||_inf giving Fz=W and tx=ty=0, T<=0.8, |u_yaw|<=1
    best = None
    for y0 in np.linspace(-0.9, 0.9, 7):
        for t0 in (0.6, 0.7, 0.8):
            x0 = np.array([0, 0, y0, t0, 0.2])
            cons = [
                {"type": "eq", "fun": lambda x: np.r_[(wrench(x[:4], lost)[0] - W) / W, wrench(x[:4], lost)[1:3] / tmax]},
                {"type": "ineq", "fun": lambda x: np.r_[x[4] - x[0], x[4] + x[0], x[4] - x[1], x[4] + x[1]]},
            ]
            o = minimize(lambda x: x[4], x0, bounds=[(-1, 1)] * 3 + [(0, 0.8), (0, 1)], constraints=cons,
                         method="SLSQP", options=dict(maxiter=400, ftol=1e-12))
            wr = wrench(o.x[:4], lost)
            if abs(wr[0] - W) < 1e-4 and np.hypot(*wr[1:3]) < 1e-5 and (best is None or o.x[4] < best[0]):
                best = (o.x[4], o.x[:4].copy(), wr)
    c2[f"lost{lost}"] = dict(
        min_u_rp_inf_for_hover_wrench=round(float(best[0]), 4),
        u=best[1].round(4).tolist(), tau_z_Nm=float(best[2][3]),
        within_setpoint_reach=bool(best[0] <= urp_max),
        steady_spin_rate_rad_s_from_rot_drag=float(np.sqrt(abs(best[2][3]) / d.config.rotational_drag_coef)))
    print(lost, c2[f"lost{lost}"])
res["c2_blind_mixer_min_rollpitch_cmd"] = c2
json.dump(res, open(P1, "w"), indent=1, default=float)
