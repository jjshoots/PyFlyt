"""Dump HEX_X geometry: A (wrench per unit pwm^2), M (blind mixer), W, constants."""
import json, sys
import numpy as np
sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/screen")
from common import geometry, make_env
env = make_env("HEX_X", mode=0, faults=False)
env.reset(seed=0)
pos, A, M, W, d = geometry(env)
c = d.controller.config.ang_vel
out = dict(pos=pos.tolist(), A=A.tolist(), M=M.tolist(), W=W, floor=d.config.pwm_floor,
           hover_T=d.controller.hover_thrust, rot_drag=d.config.rotational_drag_coef,
           kp=list(c.kp), ki=list(c.ki), kd=list(c.kd), lim=list(c.lim),
           control_hz=d.config.control_hz, spins=[int(np.sign(r.torque_coef)) for r in d.config.rotors.rotors],
           act_low=env.action_space.low.tolist(), act_high=env.action_space.high.tolist())
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print(np.array(pos)); print("A\n", A); print("M\n", M); print({k: v for k, v in out.items() if k not in ("pos","A","M")})
json.dump(out, open("/private/tmp/claude-501/s/325235656535/scratchpad/labels/geo.json", "w"), indent=1)
