"""Command a single drone to two setpoints consecutively, logging its xyz path.

Shows the quadx flight modes and setpoints: ``set_mode`` selects a mode (here 7,
position control) and ``set_setpoint`` feeds it a target. The QuadX cascade
interprets a mode-7 setpoint as ``[x, y, yaw, height]``. The xyz trajectory is
logged and plotted when matplotlib is available.
"""

import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X

# initialize the log
log = np.zeros((1000, 3), dtype=np.float32)

# environment setup
env = AviaryConfig(drones=[QUADX_CF2X], render=False).instantiate()

# set to position control (mode 7: x, y, yaw, height)
env.set_mode(7)

# for the first 500 steps, go to x=1, y=0, z=1
setpoint = np.array([1.0, 0.0, 0.0, 1.0])
env.set_setpoint(0, setpoint)

for i in range(500):
    env.step()

    # record the linear position state
    log[i] = env.state(0)[-1]

# for the next 500 steps, go to x=0, y=0, z=2, rotate 45 degrees
setpoint = np.array([0.0, 0.0, np.pi / 4, 2.0])
env.set_setpoint(0, setpoint)

for i in range(500, 1000):
    env.step()

    # record the linear position state
    log[i] = env.state(0)[-1]

env.disconnect()

# plot stuff out (headless-safe: only if matplotlib is present)
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.plot(np.arange(1000), log)
    plt.legend(["x", "y", "z"])
    # plt.show()  # uncomment for an interactive window
except ImportError:
    print("matplotlib not installed; skipping plot.")
