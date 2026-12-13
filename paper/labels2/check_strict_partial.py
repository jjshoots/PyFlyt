"""Check of the labels' strict-equilibrium figure for R-partial (1.04 on class 1): evaluate a point
found with a fixed against-spin yaw integral (I0 = 0.1) under the strict reading's constraints."""
import json, sys
sys.path.insert(0, "paper/labels2")
import model_base as mb
from model_base import KP, M, W, TMAX_ROTOR_MOMENT, eff_vec, np, solve_rate, wrench, spin_of, yaw_interval
orig = mb.yaw_interval
def against(r, kpy, B, Iy, lim=1.0):
    if isinstance(Iy, tuple) and Iy[0] == "against":
        I = -Iy[1] * np.sign(r)
        return np.clip(kpy * (-B - r) + I, -lim, lim), np.clip(kpy * (B - r) + I, -lim, lim)
    return orig(r, kpy, B, Iy, lim)
mb.yaw_interval = against
out = {}
for I0 in (0.1, 0.2):
    res = solve_rate(M, eff_vec(1, 0.32), KP[0] * np.pi, KP[2], np.pi, ("against", I0), nstart=15)
    u = np.array(res["u"]); w, pwm = wrench(u[None], M, eff_vec(1, 0.32)); w = w[0]
    r = spin_of(w[3]); lo, hi = orig(r, KP[2], np.pi, "strict")
    d = dict(I0=I0, u=u.tolist(), Fz_over_W=w[0] / W, tilt=float(np.hypot(w[1], w[2]) / TMAX_ROTOR_MOMENT), spin=float(r),
             strict_interval=[float(lo), float(hi)], u_yaw_inside_strict=bool(lo - 1e-9 <= u[2] <= hi + 1e-9),
             roll_pitch_inside=bool(max(abs(u[0]), abs(u[1])) <= KP[0] * np.pi + 1e-9))
    out[str(I0)] = d; print(d)
mb.yaw_interval = orig
res = solve_rate(M, eff_vec(1, 0.32), 1.0, KP[2], np.pi, "strict", nstart=40)
out["strict_resolve_class1"] = res["margin"]; print("strict re-solve class 1 (nstart 40):", res["margin"])
json.dump(out, open("paper/labels2/check_strict_partial.json", "w"), indent=1, default=float)
