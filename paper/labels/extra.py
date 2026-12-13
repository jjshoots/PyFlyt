"""Roll/pitch reach U with the stock yaw loop (R-gain on roll/pitch only, or a strong roll/pitch integral)."""
import sys, json
sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/labels")
from model import *
out = {}
for U in (0.1257, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
    m = [solve_rate(M, eff_vec(l), U, KP[2], np.pi, 0.0, nstart=20)["margin"] for l in (0, 1)]
    out[f"U{U}"] = m; print("U", U, [round(x, 4) for x in m], flush=True)
# verifier at U=1
out["verify_U1"] = [verify_margin(M, eff_vec(l), 1.0, KP[2], np.pi, 0.0) for l in (0, 1)]
print("verify U=1", out["verify_U1"])
json.dump(out, open("/private/tmp/claude-501/s/325235656535/scratchpad/labels/extra.json", "w"), indent=1)
