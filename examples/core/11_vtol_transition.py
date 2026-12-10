"""Fly a quadplane VTOL: hover on the lift rotors, then transition to cruise.

A quadplane is a hybrid — four vertical lift rotors flown exactly like a
multirotor, plus a forward cruise pusher and a fixed wing. The ``QUADPLANE_DEFAULT``
preset composes all of it from one config. Here we hold a hover on the lift
rotors (mode 3, the built-in multirotor hover autopilot), then switch to raw
actuator control (mode -1) to spin up the cruise motor and let the wing take
over — a hover-to-wing-borne transition.

Mode -1 takes one command per actuator, in order: the four lift rotors, then the
cruise rotor, then the five surfaces (main wing, tails, ailerons).
"""

import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADPLANE_DEFAULT

# spawn high enough to have room to accelerate away in cruise
env = AviaryConfig(
    drones=[QUADPLANE_DEFAULT.with_pose((0.0, 0.0, 20.0))], render=False
).instantiate()

# --- phase 1: hover on the lift rotors (mode 3 = level attitude, hold height) ---
env.set_mode(3)
env.set_setpoint(0, np.array([0.0, 0.0, 0.0, 20.0]))
for _ in range(240):
    env.step()
state = env.state(0)
print(
    f"After hover — height: {state[3, 2]:.2f} m, forward speed: {state[2, 1]:.2f} m/s"
)

# --- phase 2: transition — raw control, cruise motor to full, lift rotors eased ---
# actuator order: [lift x4, cruise x1, surfaces x5]
env.set_mode(-1)
transition_cmd = np.concatenate(
    [
        np.full(4, 0.62),  # lift rotors: eased but still carrying, wing loads up
        np.full(1, 1.0),  # cruise rotor: full forward thrust
        np.zeros(5),  # surfaces: neutral
    ]
)
env.set_setpoint(0, transition_cmd)
for _ in range(240):
    env.step()
state = env.state(0)
print(
    f"After transition — height: {state[3, 2]:.2f} m, forward speed: {state[2, 1]:.2f} m/s"
)

env.disconnect()
