"""Dithering sensitivity / upper check: at a fixed spin r, the policy may time-share among
reachable mixer inputs (fast dithering); the mean wrench is in the convex hull. LP over a grid.
Usage: hull.py  -> hull.json"""

import json
import sys

sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/labels")
from model import CD, KP, M, W, eff_vec, np, wrench, yaw_interval  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

PI = np.pi


def hull_margin(lost, U, kpy, B, Iy=0.0, rem=0.0, rs=np.arange(-30, 30.01, 0.25)):
    g = np.linspace(-U, U, 21)
    gt = np.linspace(0, 0.8, 17)
    best = (0.0, None)
    eff = eff_vec(lost, rem)
    for r in rs:
        lo, hi = yaw_interval(np.array(r), kpy, B, Iy)
        gy = np.unique(np.linspace(float(lo), float(hi), 11))
        R, P, Y, T = np.meshgrid(g, g, gy, gt, indexing="ij")
        U4 = np.stack([R.ravel(), P.ravel(), Y.ravel(), T.ravel()], 1)
        Wr, _ = wrench(U4, M, eff)
        Wr = Wr[np.isfinite(Wr).all(1)]
        Aeq = np.vstack([Wr[:, 1], Wr[:, 2], Wr[:, 3], np.ones(len(Wr))])
        beq = [0, 0, CD * r * abs(r), 1]
        lp = linprog(-Wr[:, 0], A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
        if lp.success and -lp.fun / W > best[0]:
            best = (-lp.fun / W, float(r))
    return best


if __name__ == "__main__":
    out = {}
    for name, kw in {
        "R-stock": dict(U=KP[0] * PI, kpy=KP[2], B=PI),
        "R-noyaw": dict(U=KP[0] * PI, kpy=0.0, B=PI),
        "R-bound_B6": dict(U=KP[0] * 6, kpy=KP[2], B=6.0),
    }.items():
        per = []
        for lost in (0, 1):  # 0,2,3,5 and 1,4 are symmetric classes
            per.append(hull_margin(lost, **kw))
        out[name] = dict(rotor0=per[0], rotor1=per[1], worst=min(p[0] for p in per))
        print(name, out[name], flush=True)
    json.dump(out, open("/private/tmp/claude-501/s/325235656535/scratchpad/labels/hull.json", "w"), indent=1)
