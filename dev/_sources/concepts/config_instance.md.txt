# Config, instantiate, Instance

PyFlyt builds each object from a Config. This page explains that pattern and its rules.

Each object that you can set up in PyFlyt is a pair of classes:

- A **Config**, with the name `<Name>Config`. It is a pydantic model that holds each parameter. It is data only.
- An **Instance**. It is the live object. Its constructor takes the Config and a context.

The `instantiate` method of the Config builds the Instance.

Most Instance names are the Config name without `Config`: `AviaryConfig` builds an `Aviary`, and `MultirotorConfig` builds a `Multirotor`.
Some names are different. For example, `RotorsConfig` builds a `Motors` component.
The [components page](components) gives the name of each component Instance.

```{pyflyt-diagram} config_tree
:alt: A config tree on the left: AviaryConfig contains a MultirotorConfig, a FixedwingConfig and a GustWindConfig, and each vehicle Config contains component Configs. An arrow labelled instantiate goes from each Config to its Instance on the right, such as Aviary, Multirotor and Motors.

The config tree of one simulation and the Instances that it builds.
```

```python
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X

config = AviaryConfig(drones=[QUADX_CF2X])  # a Config: data
aviary = config.instantiate()  # an Instance: a live simulation

print(aviary.config is config)  # True: the Instance keeps its Config
aviary.disconnect()
```

The Config is the only construction input of its Instance.
Thus a Config fully identifies the object that it builds.
[Serialization](serialization), the hash and [domain randomization](domain_randomization) all rely on this rule.
The snippets of this page run in order as one script.

## The config tree

A Config can contain other Configs.
An `AviaryConfig` contains one Config for each vehicle.
A vehicle Config contains one Config for each component.
A component Config contains one Spec for each physical element.

Thus one config tree describes one full simulation.
An environment Config adds one more level above the vehicle Config.

## Config and context

A Config does not hold runtime state.
It holds no numpy array, no physics client and no random generator.
The caller gives these objects to `instantiate` as the context.

| `instantiate` of | Context | Returns |
| --- | --- | --- |
| `AviaryConfig` | `np_random` (optional) | `Aviary` |
| A `DroneConfig` | `AviaryContext`: the Aviary, `physics_hz`, `np_random` | A `DroneInstance` |
| A `ComponentConfig`, a `CameraConfig` | `DroneContext`: the Aviary, the body id, `physics_period`, `np_random` | The component, the camera |
| A `WindFieldConfig` | `np_random` | A `WindField` |
| A `FlightControllerConfig` | `control_period`, `hover_thrust` | The flight controller |
| A `ModeControllerConfig` | `control_period` | The mode controller |
| An environment Config | `render_mode` (optional) | The environment |

You call `instantiate` on an `AviaryConfig` and on an environment Config.
The Aviary calls it on each vehicle Config.
Each vehicle calls it on each component Config.

## A Config is frozen and strict

Each Config derives from `FrozenModel`.
You cannot assign a field after construction.
A Config also rejects an unknown field. It does not drop the field silently.

```python
import pydantic

try:
    QUADX_CF2X.control_hz = 60
except pydantic.ValidationError as error:
    print("frozen:", error.errors()[0]["type"])  # frozen_instance

try:
    AviaryConfig(drones=[QUADX_CF2X], physics_hzz=240)
except pydantic.ValidationError as error:
    print("unknown field:", error.errors()[0]["type"])  # extra_forbidden
```

A Config cannot change, thus many objects can share one Config safely.
Each preset is a module constant, and each environment uses a preset as a default.

A field that holds a sequence stores a tuple, thus you cannot change its elements in place.
To change one element, give a new sequence to `replace`.

## The `replace` method

`replace` returns a copy of a Config with new values for some fields.
PyFlyt validates the copy in the same way as a new Config.
The copy always has the same class as the original.

```python
slow = QUADX_CF2X.replace({"control_hz": 60})
print(slow.control_hz, QUADX_CF2X.control_hz)  # 60 120

try:
    QUADX_CF2X.replace({"control_hz": -1})
except pydantic.ValidationError as error:
    print(error.errors()[0]["msg"])  # Input should be greater than 0
```

`with_pose` on a vehicle Config is a short form that replaces the spawn pose.

```python
moved = QUADX_CF2X.with_pose(start_pos=(2.0, 0.0, 1.0))
print(moved.start_pos)
```

To change a value deep in the config tree, replace the inner Config first.
Then replace the outer Config.
A partial dict for an inner Config raises `TypeError`.

```python
rotors = QUADX_CF2X.rotors.replace({"rotor_drag_coef": 1e-4})
with_rotor_drag = QUADX_CF2X.replace({"rotors": rotors})
print(with_rotor_drag.rotors.rotor_drag_coef)  # 0.0001

try:
    QUADX_CF2X.replace({"rotors": {"rotor_drag_coef": 1e-4}})
except TypeError:
    print("TypeError")
```

Do not use `model_copy(update=...)` from pydantic. It does not validate the new values.

## The hash

`config.hash` is a SHA-256 of the canonical `model_dump()` of the Config: PyFlyt sorts the keys and serializes the data to JSON.
Two Configs with the same content have the same hash.
The hash is the same in each process and on each platform.

```python
from PyFlyt.core.vehicles.presets import quadx_cf2x

print(QUADX_CF2X.hash == quadx_cf2x().hash)  # True: same content
print(QUADX_CF2X.hash == slow.hash)  # False

# the hash of the root includes the full config tree
print(AviaryConfig(drones=[QUADX_CF2X]).hash[:16])
```

The hash of an `AviaryConfig` or of an environment Config is a good label for a run.
The hash changes only when the description of the experiment changes.
The hash does not include the PyFlyt version. A new PyFlyt version can change the physics with the same Config. Record the hash and the PyFlyt version of each run.

The hash identifies the Config, not the trajectory.
Two machines with the same Config and the same seed can give trajectories that are not equal bit for bit.

The golden tests of the repository (`tests/golden/`) measure this difference.
They run 33 seeded rollouts of 1 to 120 control steps, that is 1 s or less, and compare them with saved trajectories.
The tolerance of the comparison is `rtol=atol=1e-11`.
The largest measured difference was `9.99e-14` with GCC 14 on Linux and `2.3e-13` on macOS arm64. The tests do not measure longer flights.

## Field types and validation

Each field uses one of the shared types in `PyFlyt.base.types`.

| Type | Meaning |
| --- | --- |
| `StrictStr`, `StrictBool`, `StrictInt` | No conversion. A bool field rejects `1`. An int field rejects `0.0`. |
| `float`, `Vec2`, `Vec3`, `Vec4` | A physical quantity, or a tuple of them. A float field accepts an `int`. |
| `PositiveFloat`, `NonNegativeFloat`, `PositiveInt`, `NonNegativeInt`, `NonNegativeVec3` | The same types with a limit on the range. |
| `UnitVec3` | A direction. PyFlyt normalizes it during validation. |
| `FrozenSequence` | A sequence. The Config stores it as a tuple. |

```python
from PyFlyt.core.components import RotorSpec

rotor = RotorSpec(
    link_id=0,
    thrust_coef=1e-9,
    torque_coef=1e-11,
    max_rpm=1e4,
    thrust_unit=(0, 0, 2),
)
print(rotor.thrust_unit)  # (0.0, 0.0, 1.0)
```

Some rules use more than one field.
Such a rule is a model validator on the Config.
The validator runs at construction, before a simulation exists.
For example, a `PIDConfig` rejects gain tuples of different lengths.
An environment Config rejects an `agent_hz` that does not divide the `control_hz` of the vehicle.

Some checks need the simulation, thus they run in `instantiate`.
A vehicle checks that its `control_hz` divides the `physics_hz` of the Aviary.
A `GeometryMixerConfig` checks that the rotor layout in the URDF is controllable.

The same module has the array types `FloatArray`, `IntArray`, `BoolArray` and `VectorLike`.
They annotate numpy arrays in an Instance and in functions.
A field does not use them.

## Related pages

- [Variant families](variant_families) explains the fields that accept more than one Config class.
- [The Aviary](aviary.md) explains the root of the config tree.
- The [glossary](../reference/glossary) defines each term.
