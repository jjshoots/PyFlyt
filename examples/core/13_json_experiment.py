"""Run an experiment that is defined only by a JSON file.

A config is the only input of everything it builds, and every config is plain
data, so a whole experiment fits in one JSON document. ``13_json_experiment.json``
holds a ``Randomizer``: its ``base`` is an ``AviaryConfig`` (a quadrotor, a
fixedwing and a gusty wind) and its ``rules`` name the fields to redraw for each
run. No vehicle, wind or distribution class is named in this script: the
``variant`` strings in the file select them.

Loading gives back the exact config that was saved, with the same ``hash``, so
the hash identifies the experiment. With the same seed, the loaded experiment
flies the same trajectory as one built in Python.

The file was written by ``tools/generate_example_experiment.py``. Edit a number
in it and run this script again to fly a different experiment.
"""

from pathlib import Path

import numpy as np

from PyFlyt.base import Randomizer
from PyFlyt.core import AviaryConfig

SEED = 0

# load: JSON text -> a validated, immutable config tree
document = Path(__file__).with_suffix(".json").read_text()
experiment = Randomizer[AviaryConfig].model_validate_json(document)
print("experiment:", experiment.hash[:12])
print("vehicles:", [drone.variant for drone in experiment.base.drones])

# one seeded generator drives the randomization and the simulation
np_random = np.random.default_rng(SEED)

# sample: apply the rules to the base, giving the AviaryConfig of this run
aviary_config = experiment.sample(np_random)
print("this run:", aviary_config.hash[:12])

# instantiate: config -> live simulation
env = aviary_config.instantiate(np_random=np_random)

# quadrotor to position control (mode 7: x, y, yaw, height), fixedwing left in
# its mode 0 (roll, pitch, yaw, thrust)
env.set_mode([7, 0])
env.set_setpoint(0, np.array([0.0, 0.0, 0.0, 2.0]))
env.set_setpoint(1, np.array([0.0, 0.0, 0.0, 0.8]))

# run: simulate for 240 steps (240/120 = 2 seconds)
for i in range(240):
    env.step()

for index, drone in enumerate(experiment.base.drones):
    print(f"{drone.variant} final position:", env.state(index)[-1])

env.disconnect()
