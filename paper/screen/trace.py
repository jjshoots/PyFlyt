import sys

import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/screen")
import sim  # noqa: E402
from common import geometry, make_env  # noqa: E402

row = sys.argv[1]
seed = int(sys.argv[2])
e = make_env("HEX_X", mode=0, faults=False)
e.reset(seed=0)
_, A, M, W, d = geometry(e)
kp = np.array(d.controller.config.ang_vel.kp)
e.close()
mode = 0 if row.startswith("R5") else -1
env = make_env("HEX_X", mode=mode, faults=True, observe=True)
obs, _ = env.reset(seed=seed)
c = sim.Ctx(env, (A, M, W))
sim.ctl_rate_aware.__defaults__[-1][0] = None
print("onsets", env.fault_onsets)
for t in range(400):
    f = obs[-6:] > 0.5
    if row == "R3":
        a = sim.ctl_motor(c, f, True)
    elif row.startswith("R3yaw"):
        a = sim.ctl_motor(c, f, True, yaw_tau_target=float(row[5:]))
    else:
        a = sim.ctl_rate_aware(c, f, kp)
    obs, r, term, trunc, info = env.step(a)
    st = env.aviary.state(0)
    if t % 10 == 0 or term:
        print(f"{t/40:5.2f} pos {np.round(st[3],2)} ang {np.round(st[1],2)} w {np.round(st[0],1)} act {np.round(a,2)} pwm {np.round(env.aviary.drones[0].pwm,2)}")
    if term or trunc:
        print(info)
        break
