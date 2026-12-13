"""(c3): steady-state reach of a rate-SETPOINT policy through the stock rate loop and blind mixer.

Steady spin, body p,q ~ 0:  u_rp = kp_rp * sp_rp, |sp|<=pi ;  u_y = kp_y*(sp_r - r), |sp_r|<=pi ;
torque balance tau_z(u) = c_drag * r|r|  (only rotational drag; pybullet damping is disabled).
Integral terms ignored (ki 5e-7 roll/pitch, 2.7e-4 yaw: <=0.03 of command over a 10 s episode).
"""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/screen")
from common import geometry, make_env, saturate  # noqa: E402

P1 = "/private/tmp/claude-501/s/325235656535/scratchpad/screen/part1.json"
res = json.load(open(P1))
env = make_env("HEX_X", mode=0, faults=False)
env.reset(seed=0)
pos, A, M, W, d = geometry(env)
kp = np.array(d.controller.config.ang_vel.kp)
cd = d.config.rotational_drag_coef
tmax = np.abs(A[1:3]).max()


def wrench(u, lost):
    pwm = saturate((M @ u)[None], d.config.pwm_floor)[0]
    w = pwm**2
    w[lost] = 0
    return A @ w


out = {}
for lost in range(6):
    best = None
    for y0 in np.linspace(-0.9, 0.9, 10):
        for r0 in np.linspace(-20, 20, 9):
            for t0 in (0.45, 0.6, 0.75):
                # x = [sp_roll, sp_pitch, sp_yaw, T, r]
                def u_of(x):
                    return np.array([kp[0] * x[0], kp[1] * x[1], kp[2] * (x[2] - x[4]), x[3]])

                def viol(x):
                    wr = wrench(u_of(x), lost)
                    return np.r_[(wr[0] - W) / W, wr[1:3] / tmax, (wr[3] - cd * x[4] * abs(x[4])) / 0.01]

                o = minimize(lambda x: float(np.sum(viol(x) ** 2)), np.array([0, 0, 0, t0, r0]),
                             bounds=[(-np.pi, np.pi)] * 3 + [(0, 0.8), (-60, 60)], method="L-BFGS-B",
                             options=dict(maxiter=2000, ftol=1e-16, gtol=1e-12))
                v = float(np.sum(viol(o.x) ** 2))
                if best is None or v < best[0]:
                    best = (v, o.x.copy())
    v, x = best
    u = np.array([kp[0] * x[0], kp[1] * x[1], kp[2] * (x[2] - x[4]), x[3]])
    wr = wrench(u, lost)
    out[f"lost{lost}"] = dict(min_sq_violation=v, setpoint=x[:4].round(4).tolist(), spin_rate=round(float(x[4]), 3),
                             u=u.round(4).tolist(), Fz_over_W=round(float(wr[0] / W), 4),
                             tilt_resid_over_rotor_moment=float(np.hypot(*wr[1:3]) / tmax),
                             feasible=bool(v < 1e-8))
    print(lost, out[f"lost{lost}"])

# also: with an UNBOUNDED yaw-rate setpoint (policy could command |sp_r|>pi)
out["note"] = ("u_rp limited to kp*pi=0.126 by the +-pi action bound and the P-dominant rate loop; "
               "yaw command = 0.08*(sp_r - r) so a spinning vehicle drives u_yaw against the spin.")
res["c3_rate_setpoint_policy_steady_state"] = out
json.dump(res, open(P1, "w"), indent=1, default=float)
