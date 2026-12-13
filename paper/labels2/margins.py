"""Task 2 (and the 50 rad/s point of task 3): steady-state margins of new body-rate cells.

Same model and solver as paper/labels (model_base.py is a copy of labels/model.py with the
geometry path pointed at labels2/geo.json). Lost rotors {0,2,3,5} and {1,4} are exact
symmetry classes (labels/sweep.py), so classes 0 and 1 are solved and expanded to six.
Writes margins.json.
"""

import json
import sys
import time

sys.path.insert(0, "paper/labels2")
from model_base import KP, LIM, M, eff_vec, np, solve_rate, verify_margin  # noqa: E402

t0 = time.time()
CELLS = {
    "R-bound-5": dict(B=5.1, kpy=KP[2]),
    "R-bound-12": dict(B=12.0, kpy=KP[2]),
    "R-noyaw-B8": dict(B=8.0, kpy=0.0),
    "R-bound-50": dict(B=50.0, kpy=KP[2]),
}
out = {}
for name, c in CELLS.items():
    U = float(min(LIM[0], KP[0] * c["B"]))
    cls = {lost: solve_rate(M, eff_vec(lost), U, c["kpy"], c["B"], 0.0, nstart=20) for lost in (0, 1)}
    ver = [verify_margin(M, eff_vec(lost), U, c["kpy"], c["B"], 0.0) for lost in (0, 1)]
    per = [cls[i]["margin"] for i in (0, 1, 0, 0, 1, 0)]
    worst = min(per)
    lab = "feasible" if worst >= 1.15 else ("infeasible" if worst < 1.0 else "band")
    out[name] = dict(B=c["B"], kpy=float(c["kpy"]), U_rp=U, per_rotor_margin=[round(x, 4) for x in per],
                     worst=round(worst, 4), label=lab, verify_class0_class1=[round(v, 4) for v in ver],
                     detail_class0=cls[0], detail_class1=cls[1])
    print(f"[{time.time()-t0:5.0f}s] {name}: per {out[name]['per_rotor_margin']} worst {worst:.4f} {lab} "
          f"verify {ver} spins {cls[0].get('spin_rad_s')} {cls[1].get('spin_rad_s')}", flush=True)
json.dump(out, open("paper/labels2/margins.json", "w"), indent=1, default=float)
