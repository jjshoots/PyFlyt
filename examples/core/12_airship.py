"""Fly a lighter-than-air airship: float, cruise, bank into a turn, then climb.

An airship needs exactly one physics primitive the other vehicles don't: static
buoyancy. The ``AIRSHIP_DEFAULT`` preset composes a buoyant envelope (a
``Buoyancy`` component) with reused parts — aerodynamic drag and a pair of
gimballed thrusters — into a near-neutrally-buoyant blimp, all from one config.

It floats on buoyancy alone; common thrust cruises, differential thrust yaws
(banking gently into the turn, as a pendulum-stable craft does), and tilting the
thrusters vectors thrust upward to climb. Mode 0 takes the compact
``[forward, yaw, climb]`` command, each in ``[-1, 1]``.
"""

import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import AIRSHIP_DEFAULT

env = AviaryConfig(
    drones=[AIRSHIP_DEFAULT.with_pose((0.0, 0.0, 15.0))], render=False
).instantiate()
env.set_mode(0)


def hold(forward: float, yaw: float, climb: float, seconds: float, label: str) -> None:
    """Holds a [forward, yaw, climb] command, then reports the airship's state."""
    env.set_setpoint(0, np.array([forward, yaw, climb]))
    for _ in range(int(seconds * 120)):
        env.step()
    pos, vel, rpy = env.state(0)[3], env.state(0)[2], env.state(0)[1]
    print(
        f"{label:16s} pos=({pos[0]:+6.1f},{pos[1]:+6.1f},{pos[2]:+5.1f}) m  "
        f"speed={np.linalg.norm(vel):4.1f} m/s  "
        f"heading={np.rad2deg(rpy[2]):+6.1f} deg  bank={np.rad2deg(rpy[0]):+5.1f} deg"
    )


# float on buoyancy alone — no thrust, it just hangs in the air
hold(0.0, 0.0, 0.0, 2.0, "float")
# cruise forward on common thrust
hold(0.6, 0.0, 0.0, 5.0, "cruise")
# bank gently into a turn with differential thrust
hold(0.5, 0.25, 0.0, 5.0, "banked turn")
# roll out and climb by vectoring thrust upward
hold(0.7, 0.0, 0.6, 4.0, "climb")
# level off and cruise on
hold(0.6, 0.0, 0.0, 3.0, "level cruise")

env.disconnect()
