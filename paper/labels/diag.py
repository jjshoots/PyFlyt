import sys, json
sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/labels")
from model import *
for lost in (0, 1):
    r = solve_rate(M, eff_vec(lost), 1.0, KP[2], np.pi, "strict", ngrid=(41,41,81,21), nstart=80)
    print(lost, json.dumps(r))
# strict split: (a) |r|<=pi with u_y free, (b) u_y = -sign(r)*1
for lost in (0,1):
    ra = solve_rate(M, eff_vec(lost), 1.0, None, np.pi, 0.0, yaw_free_u=True)
    print("free-yaw", lost, ra["margin"], ra.get("spin_rad_s"))
