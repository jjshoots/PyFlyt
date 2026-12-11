# Migration from PyFlyt 1.0 to PyFlyt 2.0

PyFlyt 2.0 is not compatible with the PyFlyt 1.0 API.
PyFlyt 2.0 has no aliases and no deprecated wrappers for the 1.0 names.
This guide gives the 2.0 replacement for each 1.0 name and each 1.0 pattern.

One idea causes each change: **a Config describes, an Instance does.**
PyFlyt 1.0 used constructor keyword arguments, option dicts, YAML files and registration calls.
In PyFlyt 2.0, each of these values is a field of a typed, frozen Config.
`config.instantiate(...)` builds the Instance.

A code block that starts with `# PyFlyt 1.0` is old code.
The docs build does not run the old code.
Each other code block is a 2.0 snippet that runs as written.

## Requirements

| | 1.0 | 2.0 |
| --- | --- | --- |
| Python | 3.11 or newer | 3.10 or newer |
| numpy | below 2.0 | 2.0 or newer |
| New dependency | | `pydantic >= 2.10, < 3` |
| Removed dependency | `pyyaml` | |
| Recommended installer | pip | uv. You can also use pip. |

## Tables of replacements

### Simulation (`PyFlyt.core`)

| # | 1.0 | 2.0 |
| --- | --- | --- |
| 1 | `Aviary(start_pos, start_orn, drone_type, ...)` | `AviaryConfig(drones=[...], ...).instantiate()` |
| 2 | `start_pos`, `start_orn` arrays on the `Aviary` | `start_pos`, `start_orn_euler` on each vehicle Config. Use `config.with_pose(start_pos, start_orn_euler)`. |
| 3 | `drone_type="quadx"` / `"fixedwing"` / `"rocket"` | The presets `QUADX_CF2X`, `FIXEDWING_DEFAULT`, `ROCKET_DEFAULT` in `PyFlyt.core.vehicles` |
| 4 | `drone_options=dict(drone_model="acrowing")` | The preset `ACROWING` |
| 5 | `drone_type_mappings={"name": MyDroneClass}` | No replacement is necessary. Put your `DroneConfig` subclass in `drones`. |
| 6 | `drone_options=dict(...)` | Fields of the vehicle Config. Change them with `config.replace({...})`. |
| 7 | `drone_options=dict(use_camera=True, camera_*=...)` | `camera=CameraConfig(...)` on the vehicle Config |
| 8 | `drone_options=dict(control_hz=...)` | `control_hz` on the vehicle Config |
| 9 | `drone_options=dict(starting_velocity=...)`, `dict(starting_fuel_ratio=...)` | `starting_velocity` on `FixedwingConfig` / `QuadplaneConfig`; `starting_fuel_ratio` on `RocketConfig` |
| 10 | `drone_options=dict(model_dir=..., drone_model=...)` and a YAML file adjacent to the URDF | `urdf_path` on the vehicle Config: an absolute path, or a path relative to the PyFlyt models. Each parameter is a field. |
| 11 | `wind_type=MyWindField, wind_options=dict(...)` | `wind=MyWindFieldConfig(...)` on the `AviaryConfig` |
| 12 | `seed=...` or `np_random=...` on the `Aviary` | `config.instantiate(np_random=np.random.default_rng(seed))` |
| 13 | `aviary.<pybullet function>(...)`, for example `aviary.loadURDF(...)` | `aviary.client.<pybullet function>(...)` |
| 14 | `isinstance(aviary, BulletClient)` is true | The Aviary owns a client: `aviary.client` |
| 15 | `AviaryInitException` | `pydantic.ValidationError` when you make a Config. `ValueError` when you instantiate it. |
| 16 | `PyFlyt.core.CameraRecorder` | No replacement. Read `drone.rgbaImg`, or use `RecordVideo` from Gymnasium on an environment. |
| 17 | `import PyFlyt` gives the subpackages | The root package gives `__version__` only. Import `PyFlyt.core`, `PyFlyt.gymnasium_envs`, `PyFlyt.pettingzoo_envs`. |

These names did not change: `set_mode`, `set_setpoint`, `set_all_setpoints`, `set_armed`, `step`, `reset`, `state`, `aux_state`, `all_states`, `all_aux_states`, `contact_array`, `register_all_new_bodies`, `register_wind_field_function`, `disconnect`, `drones`, `elapsed_time`.
The integers of the flight modes and the layout of the `(4, 3)` state also did not change.

### Vehicles and components

| # | 1.0 | 2.0 |
| --- | --- | --- |
| 18 | `PyFlyt.core.drones` (`QuadX`, `Fixedwing`, `Rocket`) | `PyFlyt.core.vehicles` (`MultirotorConfig`/`Multirotor`, `FixedwingConfig`/`Fixedwing`, `RocketConfig`/`Rocket`) |
| 19 | `QuadX` | `Multirotor`, which a `MultirotorConfig` builds. The quad-X is the preset `QUADX_CF2X`. |
| 20 | `PyFlyt.core.abstractions` | `PyFlyt.core.components` (components), `PyFlyt.core.vehicles` (base classes, camera), `PyFlyt.core.vehicles.controllers`, `PyFlyt.core.wind` |
| 21 | `DroneClass` | `DroneConfig` and `DroneInstance` |
| 22 | `Motors(p, physics_period, np_random, uav_id, motor_ids, tau, max_rpm, thrust_coef, ...)` | `RotorsConfig(rotors=[RotorSpec(...), ...]).instantiate(ctx)` |
| 23 | `LiftingSurfaces([LiftingSurface(...), ...])` | `LiftingSurfacesConfig(surfaces=[LiftingSurfaceSpec(...), ...])` |
| 24 | `BoringBodies(...)`, `Boosters(...)`, `Gimbals(...)` with array arguments | `BoringBodiesConfig`, `BoostersConfig`, `GimbalsConfig`. Each contains a list of Specs. |
| 25 | `Camera(p, uav_id, camera_id, ...)` | `CameraConfig(...)` on the vehicle Config |
| 26 | The motor map and the PID gains in `QuadX` and its YAML file | `mixer=SignMixerConfig(...)` or `GeometryMixerConfig()`, `controller=QuadXCascadeConfig(...)` on the `MultirotorConfig` |
| 27 | `PID(kp, ki, kd, limits, period)` | `PIDConfig(kp, ki, kd, lim).instantiate(period)` |
| 28 | `ControlClass` | `ModeControllerConfig` and `ModeController` |
| 29 | `drone.register_controller(controller_id, controller_constructor, base_mode)` | `mode_controllers=[MyControllerConfig(mode=..., base_mode=...)]` on the vehicle Config |
| 30 | A `WindFieldClass` subclass as `wind_type` | `WindFieldConfig` and `WindField` |
| 31 | `PyFlyt.core.abstractions.Obstacle` | No replacement. Add bodies through `aviary.client` or with `loadOBJ`. |
| 32 | Vehicle YAML files (`cf2x.yaml`, ...) | The presets in `PyFlyt.core.vehicles.presets`: a function and a constant for each |
| 33 | A direction vector that is not orthogonal or not of length 1 gives a warning. PyFlyt normalizes it. | PyFlyt normalizes a unit vector without a warning. A pair that is not orthogonal raises when you make the Config. |
| 34 | `BoringBodies.get_states()` raises `NotImplementedError` | It returns an empty array. |

### Gymnasium environments (`PyFlyt.gymnasium_envs`)

The package `PyFlyt.gym_envs` is now `PyFlyt.gymnasium_envs`. The table in "Package names", below, gives each new import path.

The behaviour of each environment changed, thus each id has a new version.
PyFlyt 2.0 does not register the old ids.
`CHANGELOG.md` gives the changes behind each new version.

| 1.0 id | 2.0 id |
| --- | --- |
| `PyFlyt/QuadX-Hover-v4` | `PyFlyt/QuadX-Hover-v5` |
| `PyFlyt/QuadX-Waypoints-v4` | `PyFlyt/QuadX-Waypoints-v5` |
| `PyFlyt/QuadX-Gates-v3` | `PyFlyt/QuadX-Gates-v4` |
| `PyFlyt/QuadX-Pole-Balance-v4` | `PyFlyt/QuadX-Pole-Balance-v5` |
| `PyFlyt/QuadX-Pole-Waypoints-v4` | `PyFlyt/QuadX-Pole-Waypoints-v5` |
| `PyFlyt/QuadX-Ball-In-Cup-v4` | `PyFlyt/QuadX-Ball-In-Cup-v5` |
| `PyFlyt/Fixedwing-Waypoints-v4` | `PyFlyt/Fixedwing-Waypoints-v5` |
| `PyFlyt/Rocket-Landing-v4` | `PyFlyt/Rocket-Landing-v5` |

The constructor arguments also changed.

| # | 1.0 | 2.0 |
| --- | --- | --- |
| 35 | `gymnasium.make(id, sparse_reward=True, agent_hz=30, ...)` | `gymnasium.make(id, config=<Env>Config(sparse_reward=True, agent_hz=30, ...))` |
| 36 | `render_mode=...`, a keyword argument among the others | A keyword argument of `make` and of the environment, adjacent to `config`. It is not a field. |
| 37 | `QuadXHoverEnv(sparse_reward=True)` | `QuadXHoverEnv(QuadXHoverEnvConfig(sparse_reward=True))` or `QuadXHoverEnvConfig(sparse_reward=True).instantiate()` |
| 38 | `env.env` (the Aviary) | `env.aviary` |
| 39 | `env.unwrapped.env.drones[0]` | `env.unwrapped.aviary.drones[0]` |
| 40 | `num_targets`, `use_yaw_targets`, `goal_reach_distance`, `goal_reach_angle` keyword arguments of the waypoint environments | `waypoints=WaypointHandlerConfig(...)` on the environment Config |
| 41 | `camera_resolution=...` on the gates environment | `camera=CameraConfig(resolution=...)` on `QuadXGatesEnvConfig` |
| 42 | `start_pos`, `start_orn` as `(1, 3)` arrays on the base environments | `start_pos`, `start_orn` as 3-tuples on the environment Config |
| 43 | `drone_options`, which the environment gave to the Aviary | `vehicle_pool=(...,)` on the environment Config. Each entry is a vehicle Config of the correct class, or a `Randomizer` of one. For one vehicle, write a tuple of one entry: `vehicle_pool=(HEX_X,)`. |
| 44 | `info` has no fixed keys. A key appears when its event occurs. | `info` has a fixed set of keys for each environment. Each key is always there. |
| 45 | `reset(options=...)` ignores an unknown key. | An unknown key raises `pydantic.ValidationError`. |
| 46 | `WaypointHandler(enable_render, num_targets, ..., np_random)` | `WaypointHandlerConfig(...).instantiate(WaypointContext(...))`. Give the random generator to `reset`. |
| 47 | No randomization of vehicle parameters | `vehicle_pool=(Randomizer(base=..., rules={...}),)` on the environment Config |
| 48 | An incorrect value fails in `reset` or in `step`. | An incorrect value raises when you make the Config. |

These items did not change: the action layouts and the observation layouts.
These items changed: the QuadX action bounds in flight modes other than `0`, and the `render()` frame.
Each QuadX action bound is finite. `max_setpoint_velocity` on the environment Config sets the bound of a linear velocity.
If a flight mode has a position or a height, the environment Config must have a finite `flight_dome_size`.
The frame is RGB, with 3 channels.
Some rewards, success limits and `info` keys also changed. `CHANGELOG.md` gives each change.
If an agent step ends in a failure, its reward is exactly the failure penalty: `-100`, or `-1000` in the dogfight.
`FlattenWaypointEnv(env, context_length)` and the rocket reset options `randomize_drop` and `accelerate_drop` also did not change.

### PettingZoo environments (`PyFlyt.pettingzoo_envs`)

The package `PyFlyt.pz_envs` is now `PyFlyt.pettingzoo_envs`.

`env.aviary`, the agent names (for example `uav_0`) and the parallel API did not change.

| # | 1.0 | 2.0 |
| --- | --- | --- |
| 49 | `MAQuadXHoverEnvV2` | `MAQuadXHoverEnv`. Its `metadata["name"]` is `ma_quadx_hover_v3`. |
| 50 | `MAFixedwingDogfightEnvV2` | `MAFixedwingDogfightEnv`. Its `metadata["name"]` is `ma_fixedwing_team_dogfight_v3`. |
| 51 | `MAFixedwingDogfightEnvV2(team_size=2, ...)` | `MAFixedwingDogfightEnv(MAFixedwingDogfightEnvConfig(team_size=2, ...))` |
| 52 | `start_pos`, `start_orn` as `(n, 3)` arrays on the QuadX environments | Lists of 3-tuples on `MAQuadXEnvConfig`. The number of agents is `len(start_pos)`. |
| 53 | One `info` for each agent. A key appears when its event occurs. | A fixed set of keys for each environment (`DogfightEnvInfo`, `AircraftEnvInfo`) |

### Package names

The environment packages have new names.
A new package, `PyFlyt.env_base`, holds the parts that the Gymnasium and the PettingZoo environments share.
`PyFlyt.env_base` imports neither Gymnasium nor PettingZoo.
These rows apply to PyFlyt 1.0 and to the alphas `2.0.0a1` to `2.0.0a3`.
There are no aliases for the old paths.

| # | Old import path | 2.0 import path |
| --- | --- | --- |
| 54 | `PyFlyt.gym_envs` (the package, the environments and their Configs) | `PyFlyt.gymnasium_envs` |
| 55 | `PyFlyt.pz_envs` (the package, the environments and their Configs) | `PyFlyt.pettingzoo_envs` |
| 56 | `PyFlyt.gym_envs.env_config` (`BaseEnvConfig`, `EnvConfig`, `RenderMode`, `AngleRepresentation`, `FAILURE_PENALTY`, `checked_env_config`) | `PyFlyt.env_base.env_config`. The package `PyFlyt.env_base` exports each of these names. |
| 57 | `PyFlyt.gym_envs.env_payloads` (`EnvInfo`, `AircraftEnvInfo`, `ResetOptions`, `parse_reset_options`) | `PyFlyt.env_base.env_payloads`. The package `PyFlyt.env_base` exports each of these names. |
| 58 | `PyFlyt.gym_envs.utils.waypoint_handler`, `moving_platform_handler`, `tether_handler`, `rotor_fault_sampler` | `PyFlyt.env_base.utils.<module>`. The package `PyFlyt.env_base` exports `WaypointHandlerConfig`, `WaypointEnvInfo`, `MovingPlatformHandlerConfig`, `PlatformOscillationSpec`, `TetherHandlerConfig` and `RotorFaultSampler`. |
| 59 | `from PyFlyt.gym_envs import WaypointHandlerConfig` and the other names of rows 56 to 58 (alphas only) | `from PyFlyt.env_base import WaypointHandlerConfig`. `PyFlyt.gymnasium_envs` does not export these names. |
| 60 | `QUADX_SETPOINT_KINDS`, `quadx_action_bounds` in `PyFlyt.gym_envs.quadx_envs.quadx_base_env`, and `airship_action_bounds` in `PyFlyt.gym_envs.airship_envs.airship_base_env` (alphas only) | `PyFlyt.env_base.action_bounds`. `PyFlyt.env_base` exports each of these names. |
| 61 | `WaypointHandler.observation_space(attitude_space)` (alphas only) | `waypoint_observation_space(attitude_space, waypoints)` in `PyFlyt.gymnasium_envs.utils.waypoint_space` |
| 62 | `PyFlyt.gym_envs.utils.pole_handler`, `PyFlyt.gym_envs.utils.flatten_waypoint_env`, `PyFlyt.gym_envs.base_env` | The same module in `PyFlyt.gymnasium_envs` |
| 63 | `quadx_action_space` in `PyFlyt.gym_envs.quadx_envs.quadx_base_env`, in a PettingZoo environment (alphas only) | `quadx_action_space` in `PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_base_env`. The Gymnasium function stays in `PyFlyt.gymnasium_envs.quadx_envs.quadx_base_env`. |

## Examples: PyFlyt 1.0 and PyFlyt 2.0

### A simulation

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
import numpy as np
from PyFlyt.core import Aviary

start_pos = np.array([[0.0, 0.0, 1.0]])
start_orn = np.array([[0.0, 0.0, 0.0]])
env = Aviary(start_pos=start_pos, start_orn=start_orn, render=False, drone_type="quadx")

env.set_mode(7)
env.set_setpoint(0, np.array([1.0, 0.0, 0.0, 1.0]))
for _ in range(100):
    env.step()
```

```python
import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X

env = AviaryConfig(drones=[QUADX_CF2X], render=False).instantiate()

env.set_mode(7)
env.set_setpoint(0, np.array([1.0, 0.0, 0.0, 1.0]))
for _ in range(100):
    env.step()
env.disconnect()
```

### Vehicles of different types

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
start_pos = np.array([[0.0, 5.0, 5.0], [3.0, 3.0, 1.0], [5.0, 0.0, 1.0]])
start_orn = np.zeros_like(start_pos)
env = Aviary(
    start_pos=start_pos,
    start_orn=start_orn,
    drone_type=["quadx", "fixedwing", "rocket"],
    drone_options=[dict(control_hz=60), dict(), dict()],
)
```

```python
from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, ROCKET_DEFAULT

env = AviaryConfig(
    drones=[
        QUADX_CF2X.with_pose(start_pos=(0.0, 5.0, 5.0)).replace({"control_hz": 60}),
        FIXEDWING_DEFAULT.with_pose(start_pos=(3.0, 3.0, 1.0)),
        ROCKET_DEFAULT.with_pose(start_pos=(5.0, 0.0, 1.0)),
    ]
).instantiate()
env.set_mode([7, 0, 0])
env.step()
env.disconnect()
```

### Vehicle parameters and the camera

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
env = Aviary(
    start_pos=start_pos,
    start_orn=start_orn,
    drone_type="quadx",
    drone_options=dict(
        use_camera=True,
        camera_angle_degrees=30,
        camera_FOV_degrees=110,
        camera_fps=30,
    ),
)
image = env.drones[0].rgbaImg
```

```python
from PyFlyt.core.vehicles import CameraConfig

drone = QUADX_CF2X.replace(
    {"camera": CameraConfig(fps=30, angle_degrees=30.0, FOV_degrees=110.0)}
)
env = AviaryConfig(drones=[drone]).instantiate()
env.step()
image = env.drones[0].rgbaImg
env.disconnect()
```

### Raw PyBullet calls

The 1.0 `Aviary` was a `BulletClient`. Thus you called each PyBullet function on the `Aviary`.
The 2.0 Aviary owns its client. Call each PyBullet function on `aviary.client`.

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
body_id = env.loadURDF("duck_vhacd.urdf", basePosition=[0.0, 0.0, 3.0])
env.changeDynamics(body_id, -1, lateralFriction=0.5)
env.register_all_new_bodies()
```

```python
env = AviaryConfig(drones=[QUADX_CF2X]).instantiate()

body_id = env.client.loadURDF("duck_vhacd.urdf", basePosition=[0.0, 0.0, 3.0])
env.client.changeDynamics(body_id, -1, lateralFriction=0.5)
env.register_all_new_bodies()
env.disconnect()
```

### A mode controller

A mode controller Config replaces `ControlClass` and `register_controller`.
The vehicle Config lists it in `mode_controllers`.
Thus the mode controller is in the config tree.
PyFlyt validates it when you make the vehicle Config.
The serialized data and the hash of the vehicle Config include it.

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
from PyFlyt.core.abstractions import ControlClass


class CustomController(ControlClass):
    def __init__(self):
        pass

    def reset(self):
        pass

    def step(self, state, setpoint):
        target_velocity = np.array([1.0, 1.0, 1.0]) - state[-1]
        return np.array([*target_velocity[:2], 0.5, target_velocity[-1]])


env.drones[0].register_controller(
    controller_constructor=CustomController, controller_id=8, base_mode=6
)
env.set_mode(8)
```

```python
from PyFlyt.base.types import FloatArray, Vec3
from PyFlyt.core.vehicles.controllers import ModeController, ModeControllerConfig


class CustomControllerConfig(ModeControllerConfig):
    """Holds a position while yawing.

    Attributes:
        target (Vec3): the position to hold.
        yaw_rate (float): the yaw rate in rad/s.
    """

    target: Vec3 = (1.0, 1.0, 1.0)
    yaw_rate: float = 0.5

    def instantiate(self, control_period: float) -> "CustomController":
        """Instantiates the live controller.

        Args:
            control_period (float): seconds per control step.

        Returns:
            CustomController: the live controller.
        """
        return CustomController(self, control_period)


class CustomController(ModeController):
    """The live controller."""

    def __init__(self, config: CustomControllerConfig, control_period: float) -> None:
        """Stacks the target into an array.

        Args:
            config (CustomControllerConfig): the config describing this controller.
            control_period (float): seconds per control step.
        """
        super().__init__(config, control_period)
        self.config: CustomControllerConfig = config
        self.target: FloatArray = np.array(config.target)

    def reset(self) -> None:
        """Resets the controller; it has no state."""

    def step(self, state: FloatArray, setpoint: FloatArray) -> FloatArray:
        """Computes the mode 6 setpoint.

        Args:
            state (FloatArray): the (4, 3) state of the vehicle.
            setpoint (FloatArray): the setpoint given to this mode, unused.

        Returns:
            FloatArray: ``[vx, vy, yaw rate, vz]``.
        """
        target_velocity = self.target - state[-1]
        return np.array([*target_velocity[:2], self.config.yaw_rate, target_velocity[-1]])


drone = QUADX_CF2X.replace(
    {"mode_controllers": [CustomControllerConfig(mode=8, base_mode=6)]}
)
env = AviaryConfig(drones=[drone]).instantiate()
env.set_mode(8)
for _ in range(100):
    env.step()
env.disconnect()
```

### PID gains

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
from PyFlyt.core.abstractions import PID

pid = PID(kp=np.array([1.0]), ki=np.array([0.1]), kd=np.array([0.0]), limits=np.array([1.0]), period=1 / 120)
```

```python
from PyFlyt.core.vehicles.controllers import PIDConfig

pid = PIDConfig(kp=(1.0,), ki=(0.1,), kd=(0.0,), lim=(1.0,)).instantiate(period=1 / 120)
output = pid.step(np.array([0.0]), np.array([0.5]))
```

The gains of the quadrotor flight controller are `PIDConfig` fields of its `QuadXCascadeConfig`:

```python
cascade = QUADX_CF2X.controller
assert cascade is not None
tuned = QUADX_CF2X.replace(
    {
        "controller": cascade.replace(
            {"z_pos": PIDConfig(kp=(2.0,), ki=(0.0,), kd=(0.0,), lim=(1.0,))}
        )
    }
)
```

Early 2.0 code used `PIDGains` and `ControlClass` from `PyFlyt.core.vehicles.controllers`.
Change these names to `PIDConfig` and `ModeControllerConfig`.

### A wind field

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
from PyFlyt.core.abstractions import WindFieldClass


class MyWindField(WindFieldClass):
    def __init__(self, my_parameter=1.0, np_random=None):
        super().__init__(np_random)
        self.strength = my_parameter

    def __call__(self, time, position):
        wind = np.zeros_like(position)
        wind[:, -1] = np.exp(position[:, -1]) * self.strength
        return wind


env = Aviary(..., wind_type=MyWindField, wind_options=dict(my_parameter=1.2))
```

```python
from PyFlyt.core.wind import WindField, WindFieldConfig


class MyWindFieldConfig(WindFieldConfig):
    """An updraft that grows with height.

    Attributes:
        strength (float): scale of the updraft.
    """

    strength: float = 1.0

    def instantiate(self, np_random: np.random.Generator) -> "MyWindField":
        """Instantiates the live wind field.

        Args:
            np_random (np.random.Generator): the simulation's random generator.

        Returns:
            MyWindField: the live wind field.
        """
        return MyWindField(self, np_random)


class MyWindField(WindField):
    """The live wind field."""

    def __init__(self, config: MyWindFieldConfig, np_random: np.random.Generator) -> None:
        """Stores the config.

        Args:
            config (MyWindFieldConfig): the config describing this wind field.
            np_random (np.random.Generator): the simulation's random generator.
        """
        super().__init__(config, np_random)
        self.config: MyWindFieldConfig = config

    def __call__(self, time: float, position: FloatArray) -> FloatArray:
        """Computes the wind velocity at each queried position.

        Args:
            time (float): simulation time in seconds.
            position (FloatArray): (n, 3) query positions.

        Returns:
            FloatArray: (n, 3) wind velocities.
        """
        wind = np.zeros_like(position)
        wind[:, -1] = np.exp(position[:, -1]) * self.config.strength
        return wind


env = AviaryConfig(drones=[QUADX_CF2X], wind=MyWindFieldConfig(strength=1.2)).instantiate()
env.step()
env.disconnect()
```

PyFlyt 2.0 supplies 3 wind fields: `ConstantWindConfig`, `PowerLawWindConfig` and `GustWindConfig`.
You can also register a function with `aviary.register_wind_field_function(function)`.
The config tree does not contain this function, and `aviary.reset()` removes it.

### A custom vehicle

A 1.0 custom vehicle was a `DroneClass` subclass with a YAML file.
You registered it through `drone_type_mappings`.
A 2.0 custom vehicle is a `DroneConfig` subclass and a `DroneInstance` subclass.
No registration call is necessary. The definition of the Config class registers it.

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
env = Aviary(
    start_pos=start_pos,
    start_orn=start_orn,
    drone_type_mappings={"rocket_brick": RocketBrick},
    drone_type="rocket_brick",
)
```

```python
# PyFlyt 2.0. The file examples/core/custom_uavs/rocket_brick_v2.py defines ROCKET_BRICK.
#
#     from custom_uavs.rocket_brick_v2 import ROCKET_BRICK
#     env = AviaryConfig(drones=[ROCKET_BRICK]).instantiate()
```

This table gives the replacement for each element of a `DroneClass`:

| 1.0 `DroneClass` | 2.0 |
| --- | --- |
| Constructor arguments and the YAML file | Fields of your `DroneConfig` subclass |
| `__init__` makes the components from arrays. | `__init__` calls `config.<component>.instantiate(self.drone_ctx)` and adds the result to `self.components`. |
| `reset()` | `_reset_hook()`. The base class resets the spawn pose and each component. |
| `update_state()` | The base class supplies it. If a component needs the airflow, override `_component_state_update(rotation)`. |
| `update_control(physics_step)`, `update_physics()` | The same two methods |
| `update_last(physics_step)` | The base class supplies it. It captures the camera image. |
| `set_mode(mode)` | Call `self._select_mode(mode)`. It validates the flight mode. |
| `self.registered_controllers`, `self.instanced_controllers` | `self.mode_controllers` and `self._cascade_mode_controller()` |

Many 1.0 custom vehicles need no new class in 2.0.
A multirotor of each layout is a `MultirotorConfig` with your URDF, your `RotorSpec` list and a `GeometryMixerConfig`.

### A Gymnasium environment

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
import gymnasium
import PyFlyt.gym_envs

env = gymnasium.make(
    "PyFlyt/QuadX-Waypoints-v4",
    sparse_reward=True,
    num_targets=2,
    goal_reach_distance=0.5,
    flight_dome_size=8.0,
    agent_hz=30,
    render_mode=None,
)
obs, info = env.reset()
aviary = env.unwrapped.env
```

```python
import gymnasium

from PyFlyt.env_base import WaypointHandlerConfig
from PyFlyt.gymnasium_envs import QuadXWaypointsEnvConfig

config = QuadXWaypointsEnvConfig(
    sparse_reward=True,
    waypoints=WaypointHandlerConfig(num_targets=2, goal_reach_distance=0.5),
    flight_dome_size=8.0,
    agent_hz=30,
)
env = gymnasium.make("PyFlyt/QuadX-Waypoints-v5", config=config, render_mode=None)
obs, info = env.reset(seed=0)
aviary = env.unwrapped.aviary
env.close()
```

`gymnasium.make` does not accept the 1.0 keyword arguments:

```python
try:
    gymnasium.make("PyFlyt/QuadX-Waypoints-v5", sparse_reward=True)
except TypeError as error:
    print(error)
```

This table gives the 2.0 location of each 1.0 keyword argument:

| 1.0 keyword argument | 2.0 |
| --- | --- |
| `sparse_reward`, `flight_mode`, `flight_dome_size`, `max_duration_seconds`, `angle_representation`, `agent_hz`, `render_resolution` | The field with the same name on the environment Config |
| `num_targets`, `use_yaw_targets`, `goal_reach_distance`, `goal_reach_angle` (waypoint environments) | `waypoints=WaypointHandlerConfig(...)` |
| `num_targets`, `goal_reach_distance`, `min_gate_height`, `max_gate_angles`, `min_gate_distance`, `max_gate_distance` (gates environment) | The field with the same name on `QuadXGatesEnvConfig`. `max_gate_angles` is a 3-tuple. |
| `camera_resolution` (gates environment) | `camera=CameraConfig(resolution=...)` |
| `goal_reach_distance`, `goal_reach_velocity` (ball-in-cup) | The field with the same name on `QuadXBallInCupEnvConfig` |
| `ceiling`, `max_displacement` (rocket) | The field with the same name on `RocketLandingEnvConfig`. `start_pos` and `starting_fuel_ratio` are new fields. |
| `render_mode` | No change: a keyword argument adjacent to `config` |

This paragraph applies to a rocket environment that you make without `gymnasium.make`.
In 2.0, `reset()` with no options randomizes the drop and accelerates the drop.
Through `gymnasium.make`, 1.0 had the same behaviour.
To drop the rocket from the spawn pose with no velocity, give `options={}`.

### A PettingZoo environment

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
from PyFlyt.pz_envs import MAFixedwingDogfightEnvV2

env = MAFixedwingDogfightEnvV2(team_size=2, flatten_observation=True, render_mode=None)
observations, infos = env.reset()
```

```python
from PyFlyt.pettingzoo_envs import MAFixedwingDogfightEnv, MAFixedwingDogfightEnvConfig

config = MAFixedwingDogfightEnvConfig(team_size=2, flatten_observation=True)
env = MAFixedwingDogfightEnv(config, render_mode=None)
observations, infos = env.reset(seed=0)
env.close()
```

```python
# PyFlyt 1.0
# doc: no-run: PyFlyt 1.0 API, shown for comparison
from PyFlyt.pz_envs import MAQuadXHoverEnvV2

env = MAQuadXHoverEnvV2(start_pos=np.array([[0.0, 0.0, 1.0], [0.0, 2.0, 1.0]]), start_orn=np.zeros((2, 3)))
```

```python
from PyFlyt.pettingzoo_envs import MAQuadXHoverEnv, MAQuadXHoverEnvConfig

config = MAQuadXHoverEnvConfig(
    start_pos=[(0.0, 0.0, 1.0), (0.0, 2.0, 1.0)],
    start_orn=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
)
env = MAQuadXHoverEnv(config)
observations, infos = env.reset(seed=0)
env.close()
```

## Changes of behaviour

These changes are not new names. The same call can give a different result in 2.0.

- **Throttle noise.** In 1.0, the throttle noise of motors and boosters was one draw for all actuators, with a bias. In 2.0, each actuator has its own draw with a mean of zero. If `noise_ratio > 0`, the flight path of a vehicle is different from 1.0.
- **Height loops after a mode change.** In 2.0, `set_mode` resets the height PID loops of the quadrotor. 1.0 kept their integrators.
- **Hover thrust in the height loops.** In 2.0, the height controller of a multirotor adds the hover thrust to its output in flight modes 1 to 7. The vehicle calculates the hover thrust from its mass and its rotors. In 1.0, the integrator had to build this thrust, and the vehicle fell below a height setpoint at the start. In these flight modes, the flight path of a vehicle is different from 1.0.
- **Multi-agent action buffers.** In 2.0, the PettingZoo environments set the current action and the previous action to zero on `reset`. In 1.0, the first observation of a rollout sometimes contained the last action of the previous rollout.
- **Rocket spawn pose.** In 2.0, a `reset` with `randomize_drop` does not change the spawn pose of subsequent resets.
- **Dogfight spawn height.** In 2.0, `spawn_min_height` and `spawn_max_height` set the height. 1.0 used the radius bounds for the height.
- **Validation.** A Config rejects unknown fields, incorrect types and values that do not agree. In 1.0, PyFlyt ignored an unknown argument. In 2.0, the same code raises.
- **`info`.** Each key of `info` is there from the first `reset`. Its value is `False` or zero until its event occurs.

## New in 2.0

These features have no 1.0 equivalent:

- the hash of a Config (`config.hash`)
- JSON serialization of a full simulation
- domain randomization (`Randomizer`)
- new presets: `HEX_X`, `OCT_X`, `COAX_X8`, `Y6`, `QUADPLANE_DEFAULT`, `AIRSHIP_DEFAULT`
- the geometry mixer
- optional rotor effects: ground effect, rotor drag, battery sag
- wind fields that PyFlyt supplies
- the buoyancy component

The changelog lists all the changes.
