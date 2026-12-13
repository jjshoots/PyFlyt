"""Task 4: how long the rate loop's integral needs to change a label.

PID (PyFlyt/core/vehicles/controllers/_pid_impl.py:90-92): I <- clip(I + ki*e*period, +-lim),
so dI/dt = ki*e. Defaults (PyFlyt/core/vehicles/presets.py:86-91): ki = (5e-7, 5e-7, 2.7e-4),
lim = (1, 1, 1), kp = (0.04, 0.04, 0.08). Control at 120 Hz (presets.py: control_hz=120).

Roll/pitch: at a level hover w_x = w_y = 0, so e = sp, |e| <= B and the integral winds in the
direction of the command, i.e. it only ADDS reach: U = kp*B + I. It changes a label only where
reach is the limit and I-labelled: R-noyaw (and we check R-bound-5 and R-stock with full reach).
Yaw: e = sp - r. For |r| > B the error has the sign of -r whatever the policy does, so the
integral winds AGAINST the spin; it can only lower a margin. Its effect on the F cells
R-bound and R-partial is computed with a signed integral I_y = -I0*sign(r).
"""

import json
import sys

sys.path.insert(0, "paper/labels2")
import model_base as mb  # noqa: E402
from model_base import KI, KP, M, eff_vec, np, solve_rate  # noqa: E402

out = {}
PI = np.pi
# --- roll/pitch
B_thr = {"1.0": 4.465828691528995, "1.15": 4.84418184522591}  # labels.json R-noyaw_bound_thresholds
rp = {}
for k, B in B_thr.items():
    I_need = KP[0] * B - KP[0] * PI
    rate = KI[0] * PI  # largest steady wind rate: sp at the bound, w_x = 0
    rp[k] = dict(U_needed=KP[0] * B, I_needed=I_need, wind_rate_per_s=rate, time_s=I_need / rate)
out["roll_pitch_R-noyaw"] = rp
out["roll_pitch_max_in_10s"] = KI[0] * PI * 10
print("roll/pitch R-noyaw:", rp)

# does full roll/pitch reach (U=1) flip any other I cell? (stock yaw loop)
for name, B in (("R-stock", PI), ("R-bound-5", 5.1)):
    m = [solve_rate(M, eff_vec(l), 1.0, KP[2], B, 0.0, nstart=15)["margin"] for l in (0, 1)]
    out[f"{name}_with_rollpitch_reach_1"] = m
    print(name, "roll/pitch reach 1:", m)


# --- yaw: integral against the spin
def yaw_interval_against(r, kpy, B, Iy, lim=1.0):
    if isinstance(Iy, tuple) and Iy[0] == "against":
        I = -Iy[1] * np.sign(r)
        return np.clip(kpy * (-B - r) + I, -lim, lim), np.clip(kpy * (B - r) + I, -lim, lim)
    return _orig(r, kpy, B, Iy, lim)


_orig = mb.yaw_interval
mb.yaw_interval = yaw_interval_against

yaw = {}
for name, B, rem in (("R-partial", PI, 0.32), ("R-bound", 9.6, 0.0)):
    rows = {}
    for I0 in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        res = [solve_rate(M, eff_vec(l, rem), KP[0] * B, KP[2], B, ("against", I0), nstart=15) for l in (0, 1)]
        rows[str(I0)] = dict(margins=[r["margin"] for r in res], spins=[r.get("spin_rad_s") for r in res])
        print(name, I0, rows[str(I0)], flush=True)
    yaw[name] = rows
out["yaw_against_spin"] = yaw
json.dump(out, open("paper/labels2/integrator.json", "w"), indent=1, default=float)
