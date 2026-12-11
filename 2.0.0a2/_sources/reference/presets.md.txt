# Presets

A preset is a complete vehicle Config that PyFlyt supplies.
Each preset has a builder function, which returns a new Config, and a constant, which holds one Config.

The build generates this table from `PyFlyt.core.vehicles.presets`.

```{pyflyt-presets}
```

A Config is frozen, thus it is safe to use the constant in many places.
To make a different vehicle, call `replace` on the constant.

```python
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.vehicles.presets import HEX_X, quadx_cf2x

print(quadx_cf2x() == QUADX_CF2X)  # True
slow = QUADX_CF2X.replace({"control_hz": 60})
print(slow.control_hz, len(HEX_X.rotors.rotors))  # 60 6
```

The presets module also supplies one vehicle pool, `MORPHOLOGY_FRAMES`, with the builder `morphology_frames()`.
A vehicle pool is a tuple of vehicle Configs or Randomizers, for the `vehicle_pool` field of an environment Config.
`MORPHOLOGY_FRAMES` holds 5 randomized multirotors with 4 to 8 rotors.
It is the default `vehicle_pool` of `PyFlyt/Multirotor-Waypoints-v0`.

```python
from PyFlyt.core.vehicles import MORPHOLOGY_FRAMES

print(len(MORPHOLOGY_FRAMES))  # 5
```

The [flight modes page](flight_modes.md) gives the setpoint of each built-in flight mode.
