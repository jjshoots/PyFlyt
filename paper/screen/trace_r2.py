import sys
import numpy as np
sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/screen")
from common import make_env
for faults in (True, False):
    env = make_env("HEX_X", mode=0, faults=faults)
    obs, _ = env.reset(seed=0)
    d = env.aviary.drones[0]
    T = d.controller.hover_thrust
    print("faults", faults, "hover_T", T, "start z", env.aviary.state(0)[3])
    for t in range(80):
        obs, r, term, trunc, info = env.step(np.array([0, 0, 0, T]))
        st = env.aviary.state(0)
        if t % 4 == 0 or term:
            print(f"{(t+1)/40:5.3f} z {st[3][2]:.3f} vz {st[2][2]:.2f} ang {np.round(st[1],2)} pwm {np.round(d.pwm,3)}")
        if term:
            print(info); break
