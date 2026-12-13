"""Sanity check (headless, DIRECT): hold the policy input of a computed hover equilibrium
open-loop from a level, non-spinning start with rotor 0 lost at t=0, and compare the
settled spin rate and vertical acceleration with the model. No attitude/position feedback:
tilt and drift are expected (marginal modes); only spin and the vertical balance are checked."""
import json
import sys

import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.components.motors import RotorFaultSpec
from PyFlyt.core.vehicles.presets import HEX_X

CASES = {  # name: (mode, action, model spin) from stability_raw_all.json, lost rotor 0
    "R-bound": (0, [2.8999, -4.3499, -6.5373, 0.6724], -7.325),
    "R-noyaw+B(yaw gains 0)": (0, [2.1856, -3.2784, 0.0, 0.6525], -9.274),
    "M-0.8": (-1, [0.0, 0.7021, 0.6952, 0.0979, 0.6952, 0.7021], -1.901),
}
out = {}
for name, (mode, act, r_model) in CASES.items():
    rotors = list(HEX_X.rotors.rotors)
    rotors[0] = rotors[0].replace({"fault": RotorFaultSpec(onset=0.0, effectiveness=0.0)})
    veh = HEX_X.replace({"rotors": HEX_X.rotors.replace({"rotors": tuple(rotors)}), "start_pos": (0.0, 0.0, 50.0)})
    if "noyaw" in name:
        c = veh.controller
        veh = veh.replace({"controller": c.replace({"ang_vel": c.ang_vel.replace({"kp": (0.04, 0.04, 0.0), "ki": (5e-7, 5e-7, 0.0), "kd": (1e-4, 1e-4, 0.0)})})})
    av = AviaryConfig(drones=[veh], render=False).instantiate(np_random=np.random.default_rng(0))
    av.set_mode(mode)
    av.set_setpoint(0, np.array(act))
    rs, vz, tilt = [], [], []
    for i in range(360):  # 3 s at 120 Hz
        av.step()
        s = av.state(0)
        rs.append(s[0][2]); vz.append(s[2][2]); tilt.append(float(np.hypot(s[1][0], s[1][1])))
    rs, vz = np.array(rs), np.array(vz)
    az = (vz[-1] - vz[-121]) / 1.0
    out[name] = dict(model_spin=r_model, sim_spin_last1s_mean=float(rs[-120:].mean()), sim_spin_std=float(rs[-120:].std()),
                     vertical_accel_last1s=float(az), tilt_rad_end=tilt[-1], tilt_rad_max=max(tilt))
    print(name, out[name], flush=True)
    av.disconnect()
json.dump(out, open("paper/labels2/sanity_rollout.json", "w"), indent=1)
