"""All cells. Writes cells_raw.json."""

import json
import sys
import time

sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/labels")
from model import KI, KP, LIM, M, aware_mixer, eff_vec, np, solve_motor, solve_rate  # noqa: E402

OUT = "/private/tmp/claude-501/s/325235656535/scratchpad/labels/cells_raw.json"
PI = np.pi
t0 = time.time()


def rate_cell(B=PI, k=1.0, kpy=None, U_extra=0.0, Iy=0.0, rem=0.0, aware=False, yaw_free_u=False, Urp=None):
    kp = KP * k
    if kpy is None:
        kpy = kp[2]
    U = Urp if Urp is not None else float(min(LIM[0], kp[0] * B + U_extra))
    # reflection symmetry of HEX_X (x->-x, y->-y; spin and yaw sign flip): lost rotors
    # {0,2,3,5} and {1,4} are two exact classes (checked on R-stock with all six)
    cls = {}
    for lost in (0, 1):
        Mx = aware_mixer(lost, rem) if aware else M
        cls[lost] = solve_rate(Mx, eff_vec(lost, rem), U, kpy, B, Iy, yaw_free_u=yaw_free_u, nstart=20)
    per = [cls[0], cls[1], cls[0], cls[0], cls[1], cls[0]]
    m = [p["margin"] for p in per]
    w = int(np.argmin(m))
    return dict(U_rp=U, kpy=kpy, B=B, per_rotor_margin=[round(x, 4) for x in m], worst=round(min(m), 4),
                worst_rotor=w, worst_detail=per[w],
                spins=[round(p.get("spin_rad_s", float("nan")), 2) for p in per])


def label(m):
    return "feasible" if m >= 1.15 else ("infeasible" if m < 1.0 else "band")


def log(name, c):
    print(f"[{time.time()-t0:6.1f}s] {name}: worst {c['worst']} per {c['per_rotor_margin']} spins {c.get('spins')}", flush=True)


def bisect(f, lo, hi, target, it=9):
    """smallest x in [lo,hi] with f(x) >= target, f assumed nondecreasing."""
    if f(hi) < target:
        return None
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if f(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


R = {}
# 1-2 motor cells
for cap in (0.8, 0.65):
    per = [solve_motor(cap, eff_vec(l)) for l in range(6)]
    R[f"M-{cap}"] = dict(cap=cap, per_rotor_margin=[round(p["margin"], 4) for p in per],
                         worst=round(min(p["margin"] for p in per), 4), worst_detail=per[0])
m1 = R["M-0.8"]["worst"] / 0.64
R["motor_cap_for_margin"] = {str(t): float(np.sqrt(t / m1)) for t in (1.0, 1.15, 1.30)}
print(R["motor_cap_for_margin"])

# 3 R-stock (E0 primary), E10 yaw integral, strict
R["R-stock"] = rate_cell(); log("R-stock", R["R-stock"])
Irp10 = KI[0] * PI * 10
R["R-stock_E10"] = rate_cell(U_extra=Irp10, Iy=("wind", KI[2] * 10)); log("R-stock_E10", R["R-stock_E10"])
R["R-stock_strict"] = rate_cell(Urp=1.0, Iy="strict"); log("R-stock_strict", R["R-stock_strict"])

# 4 R-bound
sweepB = {}
for B in (PI, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 60, 100):
    c = rate_cell(B=B); sweepB[f"{B:.4g}"] = c["worst"]; log(f"B={B:.4g}", c)
R["R-bound_sweep"] = sweepB
fB = lambda B: rate_cell(B=B)["worst"]
R["R-bound_thresholds"] = {str(t): bisect(fB, PI, 100, t) for t in (1.0, 1.15, 1.30)}
print("B thresholds", R["R-bound_thresholds"])
if R["R-bound_thresholds"]["1.3"] is not None:
    R["R-bound"] = rate_cell(B=R["R-bound_thresholds"]["1.3"] * 1.001); log("R-bound", R["R-bound"])

# 5 R-gain
sweepK = {}
for k in (1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100):
    c = rate_cell(k=k); sweepK[str(k)] = c["worst"]; log(f"k={k}", c)
R["R-gain_sweep"] = sweepK
fK = lambda k: rate_cell(k=k)["worst"]
R["R-gain_thresholds"] = {str(t): bisect(fK, 1, 100, t) for t in (1.0, 1.15, 1.30)}
print("k thresholds", R["R-gain_thresholds"])
if R["R-gain_thresholds"]["1.3"] is not None:
    R["R-gain"] = rate_cell(k=R["R-gain_thresholds"]["1.3"] * 1.001); log("R-gain", R["R-gain"])

# 6 R-int: integral reach after a wind-up window tau, ki scaled by s (lim fixed at 1)
def int_cell(s, tau):
    return rate_cell(U_extra=s * KI[0] * PI * tau, Iy=("wind", s * KI[2] * tau))
sweepI = {}
for tau in (0.5, 1.0, 8.0):
    for s in (1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
        c = int_cell(s, tau); sweepI[f"tau{tau}_s{s:g}"] = c["worst"]; log(f"int tau={tau} s={s:g}", c)
R["R-int_sweep"] = sweepI
R["R-int_thresholds"] = {}
for tau in (0.5, 1.0, 8.0):
    f = lambda ls: int_cell(10**ls, tau)["worst"]
    x = bisect(f, 0, 7, 1.30, it=12)
    R["R-int_thresholds"][f"tau{tau}"] = None if x is None else 10**x
print("int thresholds", R["R-int_thresholds"])

# 7 R-noyaw
R["R-noyaw"] = rate_cell(kpy=0.0); log("R-noyaw", R["R-noyaw"])
R["R-noyaw_strict"] = rate_cell(kpy=0.0, Urp=1.0, Iy="strict"); log("R-noyaw_strict", R["R-noyaw_strict"])

# 8 R-noyaw + bound / gain
sweepNB, sweepNK = {}, {}
for B in (PI, 4, 5, 6, 8, 10, 15, 25):
    c = rate_cell(B=B, kpy=0.0); sweepNB[f"{B:.4g}"] = c["worst"]; log(f"noyaw B={B:.4g}", c)
for k in (1, 1.5, 2, 3, 4, 6, 8):
    c = rate_cell(k=k, kpy=0.0); sweepNK[str(k)] = c["worst"]; log(f"noyaw k={k}", c)
R["R-noyaw_bound_sweep"], R["R-noyaw_gain_sweep"] = sweepNB, sweepNK
R["R-noyaw_bound_thresholds"] = {str(t): bisect(lambda B: rate_cell(B=B, kpy=0.0)["worst"], PI, 100, t) for t in (1.0, 1.15, 1.30)}
R["R-noyaw_gain_thresholds"] = {str(t): bisect(lambda k: rate_cell(k=k, kpy=0.0)["worst"], 1, 100, t) for t in (1.0, 1.15, 1.30)}
print("noyaw thresholds", R["R-noyaw_bound_thresholds"], R["R-noyaw_gain_thresholds"])

# 9 R-partial
sweepP = {}
for rem in np.round(np.arange(0, 1.0001, 0.05), 2):
    c = rate_cell(rem=float(rem)); sweepP[f"{rem:.2f}"] = c["worst"]; log(f"rem={rem:.2f}", c)
R["R-partial_sweep"] = sweepP
fP = lambda x: rate_cell(rem=x)["worst"]
R["R-partial_thresholds"] = {str(t): bisect(fP, 0, 1, t) for t in (1.0, 1.15, 1.30)}
print("partial thresholds", R["R-partial_thresholds"])

# 10 R-aware
R["R-aware"] = rate_cell(aware=True); log("R-aware", R["R-aware"])
# 11 allocation-only
for nm, aw in (("Alloc-blind", False), ("Alloc-aware", True)):
    R[nm] = rate_cell(yaw_free_u=True, Urp=1.0, aware=aw); log(nm, R[nm])

json.dump(R, open(OUT, "w"), indent=1, default=float)
print("done", time.time() - t0)
