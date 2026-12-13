"""Task 3: bound 50 rad/s. Hover equilibria at a FIXED spin r (thrust = weight), their input and
rotor headroom, local stabilisability, and a 10 s LQR rollout at r = 15 rad/s (the screen's spin).
Writes hint50.json."""

import json
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, "paper/labels2")
import lqr_rollout as LR  # noqa: E402
from stability import CELLS, FLOOR, TMAX, A, M, W, analyse, headroom, saturate, spin_of  # noqa: E402

out = {}
for lost in (0, 1):
    cell = CELLS["R-bound-50"](lost)
    kp = cell.kp
    sgn = -1 if lost == 0 else 1  # spin sign of this class (stability_raw_all.json)
    rows = []
    for rabs in (8, 10, 12, 13, 14, 14.5, 15, 15.3, 15.6):
        r = sgn * rabs

        def parts(x):
            u = np.array([x[0], x[1], x[2]])
            pwm = saturate(M @ np.r_[u, x[3]])[0]
            wr = (A * cell.eff) @ pwm**2
            a = np.array([u[0] / kp[0], u[1] / kp[1], r + u[2] / kp[2], x[3]])
            return wr, a, pwm

        live = [j for j in range(6) if j != lost]

        def hr(x):
            wr, a, pwm = parts(x)
            p = pwm[live]
            return np.r_[headroom(a, cell.lo, cell.hi), (p - FLOOR) / (1 - FLOOR), (1 - p) / (1 - FLOOR)]

        cons = [{"type": "eq", "fun": lambda z: (parts(z[:4])[0] - [W, 0, 0, 1e-4 * r * abs(r)]) * [1, 20, 20, 50]},
                {"type": "ineq", "fun": lambda z: hr(z[:4]) - z[4]}]
        best = None
        rng = np.random.default_rng(0)
        for _ in range(40):
            z0 = np.r_[rng.uniform(-0.3, 0.3, 3), rng.uniform(0.45, 0.8), 0.0]
            o = minimize(lambda z: -z[4], z0, bounds=[(-1, 1)] * 3 + [(0, TMAX), (-1, 1)], constraints=cons,
                         method="SLSQP", options=dict(maxiter=500, ftol=1e-12))
            wr, a, pwm = parts(o.x[:4])
            if np.max(np.abs(wr - [W, 0, 0, 1e-4 * r * abs(r)])) > 1e-6:
                continue
            if best is None or o.x[4] > best[4]:
                best = o.x.copy()
        if best is None:
            rows.append(dict(spin=r, hover=False))
            print(lost, r, "no hover equilibrium", flush=True)
            continue
        wr, a, pwm = parts(best[:4])
        h = hr(best[:4])
        eq = dict(a=a, r=spin_of(wr[3]), pwm=pwm, u=best[:3], T=best[3])
        an = analyse(cell, eq, [])
        row = dict(spin=r, hover=True, a=np.round(a, 3).tolist(), pwm=np.round(pwm, 3).tolist(),
                   min_headroom_all=round(float(h.min()), 4), policy_headroom=np.round(h[:4], 3).tolist(),
                   rotor_headroom_min=round(float(h[4:].min()), 4),
                   stabilisable=an["all_inputs"]["stabilisable"],
                   open_loop_max_real=max(z.real for z in an["open_loop_eigs"]))
        if rabs in (15,):
            # LQR rollout at this equilibrium
            res = []
            for seed in range(3):
                orig = LR.eq_rate
                LR.eq_rate = lambda c, _eq=eq: _eq
                res.append(LR.run("R-bound-50", lost, seed))
                LR.eq_rate = orig
            row["lqr_rollouts"] = [dict(survived_s=x["survived_s"], dist=x["mean_dist_last2s"], spin=x["spin_mean_last2s"],
                                        clipped=x["steps_with_clipped_action"]) for x in res]
        rows.append(row)
        print(lost, row, flush=True)
    out[f"lost{lost}"] = rows
json.dump(out, open("paper/labels2/hint50.json", "w"), indent=1, default=str)
