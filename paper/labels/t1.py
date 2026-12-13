import sys, time, json
sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/labels")
from model import *
for cap in (0.8, 0.65, 1.0):
    print(cap, [round(solve_motor(cap, eff_vec(l))["margin"], 4) for l in range(6)], solve_motor(cap, eff_vec(0)))
B = np.pi
t = time.time()
for l in range(6):
    r = solve_rate(M, eff_vec(l), min(1, KP[0]*B), KP[2], B, 0.0)
    print(l, round(time.time()-t,1), json.dumps(r))
r = solve_rate(M, eff_vec(0), 1.0, None, B, 0.0, yaw_free_u=True)
print("alloc", json.dumps(r))
