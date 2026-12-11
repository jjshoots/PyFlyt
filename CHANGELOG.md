# Changelog

All notable changes to PyFlyt are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Releases before 2.0.0 are documented in the [GitHub releases](https://github.com/jjshoots/PyFlyt/releases).

## [2.0.0] - Unreleased

PyFlyt 2.0 is a rewrite around one pattern: every configurable thing is a typed, immutable pydantic config that instantiates a live object.
It breaks the 1.0 API throughout and ships no compatibility layer.
`MIGRATION.md` maps every 1.0 name to its replacement.

The first alpha, `2.0.0a1`, was published on 2026-12-11 and contains everything in this section.
Install it with `pip install "pyflyt>=2.0.0a1"`.
Later alphas add to this section.
The second alpha, `2.0.0a2`, the third, `2.0.0a3`, and the fourth, `2.0.0a4`, were published on 2026-12-11. An entry that names `2.0.0a1` describes a change since that alpha.

### Added

- **Config kernel** (`PyFlyt.base`): `ClassConfig` with `instantiate()`, `ClassInstance`, and `FrozenModel`, the frozen and strict base of all config data.
- `FrozenModel.replace()` to derive a validated copy of a config, and `FrozenModel.hash`, a stable SHA-256 of the config's content.
- **Variant families**: polymorphic config families that register their members by class name, `Root.resolve()` to load any member from data, and `AnyVariant` for fields that accept any member.
- Shared field types in `PyFlyt.base.types`: strict scalars, range-constrained numbers, `Vec2`/`Vec3`/`Vec4`, the self-normalizing `UnitVec3`, and the array aliases `FloatArray`, `IntArray`, `BoolArray`, `VectorLike`.
- **`AviaryConfig`**, the root of the config tree: one serializable, hashable object that describes a whole simulation, including a JSON round trip of mixed fleets.
- **Domain randomization**: `Randomizer`, which samples validated configs from a base config and `path -> distribution` rules, and the distribution family `UniformConfig`, `NormalConfig`, `ScaledConfig`, `ShiftedConfig`, `ChoiceConfig`.
- A `vehicle_pool` field on every environment config, the one vehicle slot: a non-empty tuple whose entries are vehicle configs of the env's family or `Randomizer`s over one. Each episode (each agent, in the PettingZoo envs) flies one entry: a pool of one entry makes no random draw, a larger pool draws one index from the env's generator, and a `Randomizer` entry is sampled. The Gymnasium bases keep the drawn index as `pool_index`. Every entry must share one `control_hz` and give the env the same spaces; the QuadX Gymnasium envs accept mixed rotor counts and zero-pad the auxiliary state to the largest.
- **Generic multirotor**: `MultirotorConfig` / `Multirotor` for any rotor count and layout, with the mixer family `SignMixerConfig` and `GeometryMixerConfig`. The geometry mixer derives the allocation from the rotor positions in the URDF and rejects a layout that is not controllable.
- Multirotor presets `HEX_X`, `OCT_X`, `COAX_X8` and `Y6`.
- **Quadplane VTOL**: `QuadplaneConfig` / `Quadplane` and the preset `QUADPLANE_DEFAULT`.
- **Airship**: `AirshipConfig` / `Airship`, the preset `AIRSHIP_DEFAULT` (at the default spawn pose, like every preset: set one with `with_pose(...)`), and the new `Buoyancy` component (`BuoyancySpec`, `BuoyancyConfig`).
- Opt-in rotor fidelity on `RotorsConfig`, all off by default: ground effect (`ground_effect`), rotor drag (`rotor_drag_coef`) and battery voltage sag (`BatterySpec`).
- Rotor faults: `RotorSpec.fault` takes a `RotorFaultSpec` that, from its `onset` time on, scales the rotor's thrust, torque and rotor drag by `effectiveness`, or holds its pwm at `stuck_pwm`. The mixer and the flight controller do not see the fault. `UnitInterval`, a float in `[0, 1]`, joins `PyFlyt.base.types`.
- Static obstacles: `ObstacleSpec` and `AviaryConfig.obstacles`, boxes, cylinders and spheres that drones collide with, part of the config and its hash. They spawn after the drones, so drone body ids do not change; `Aviary.obstacle_ids` holds their body ids.
- `GLIDER`, an unpowered fixed-wing preset: `FixedwingConfig.rotors` may be `None`, and `FixedwingConfig.num_actuators` gives the length of the mode -1 command and of the auxiliary state.
- Built-in wind models as configs: `ConstantWindConfig`, `PowerLawWindConfig` and `GustWindConfig`.
- `ThermalWindConfig` (`ThermalSpec`), a static field of thermal updrafts with sink rings, below a cloud-base ceiling.
- **Controllers as config**: `QuadXCascadeConfig` (the cascaded PID controller of the quadrotor, with its gains as data), `PIDConfig`, and `ModeControllerConfig` / `ModeController` for custom flight modes listed in `DroneConfig.mode_controllers`.
- `CameraConfig` as a field of every vehicle config.
- Preset builder functions in `PyFlyt.core.vehicles.presets` (`quadx_cf2x()`, `fixedwing_default()`, ...) beside the preset constants.
- **Typed environment configs**: one config class per environment (`QuadXHoverEnvConfig`, `RocketLandingEnvConfig`, `MAFixedwingDogfightEnvConfig`, ...), each with `instantiate(render_mode)`, and `WaypointHandlerConfig` for the waypoint tasks.
- Typed info models (`EnvInfo`, `AircraftEnvInfo`, `WaypointEnvInfo`, `BallInCupEnvInfo`, `RocketEnvInfo`, `DogfightEnvInfo`) and typed reset options (`ResetOptions`, `RocketResetOptions`).
- Common environment bases `PyFlytBaseEnv` (Gymnasium) and `MAPyFlytBaseEnv` (PettingZoo), which own the `reset` and `step` skeletons and expose hooks.
- `wind` and `wind_randomizer` fields on every environment config, and the `sample_wind_config` hook of the env bases: a fixed wind, or a new wind sampled each episode.
- The `scene_obstacles` hook of `PyFlytBaseEnv`: a task returns the static obstacles of each episode.
- The QuadX environments take any multirotor: `num_rotors` and `auxiliary_dim` on the QuadX env configs size the auxiliary state and the flight mode -1 action from the vehicle (Gymnasium and PettingZoo).
- The Fixedwing environment bases size their spaces from the vehicle: an unpowered vehicle such as `GLIDER` flies with a 3-value action (roll, pitch, yaw), and the auxiliary state has one value per actuator. The PettingZoo fixed-wing envs reject an unpowered vehicle.
- `MAPyFlytBaseEnv` takes one action space, auxiliary size and flight mode per agent, so a fleet can mix vehicles: `action_spaces`, `auxiliary_dims` and `flight_modes`, `sample_drone_config(agent_id)` and `past_action_by_id(agent_id)`.
- `max_setpoint_velocity` on the QuadX environment configs (Gymnasium and PettingZoo): the bound of a linear-velocity action, in m/s; default `pi`, the bound PyFlyt 1.0 gave every non-thrust action value.
- `SetpointBounds` and `ModeControllerConfig.setpoint_bounds()`: a custom flight mode declares the finite bounds that a QuadX environment uses as its action space.
- `FAILURE_PENALTY` (`-100`), the `failure_penalty` of both environment bases, and their `mark_failure()` hook, which ends a step as a failure.
- `Aviary.client`, the explicit handle to the PyBullet client.
- `PyFlyt.__version__`, and a `py.typed` marker: the package ships its type hints.
- Support for Python 3.10 and for numpy 2.
- Examples `11_vtol_transition.py` and `12_airship.py`.
- Generator scripts for the bundled airframes: `tools/generate_multirotor_frames.py` and `tools/generate_airship.py`.
- Golden regression fixtures (`tests/golden/`), a fast test tier (`pytest --fast`), and headless-by-default tests (`pytest --gui` opts in to the PyBullet window).
- Documentation for 2.0: getting started, concepts, how-to guides, a page per environment, API reference, and a migration guide.
- Versioned documentation site with a version switcher: `stable/` (the 1.0 docs until 2.0.0 final), one folder per release (`2.0.0a1/`), and `dev/` (the tip of `v2`). Pre-release and dev pages show a banner that links to `stable/`. CI publishes to the `gh-pages` branch; the built HTML is no longer committed in `docs/`.
- Unverified environments: `PyFlyt.gymnasium_envs.UNVERIFIED_ENV_IDS` and `PyFlyt.pettingzoo_envs.UNVERIFIED_ENVS` list the environments whose task no trained policy has yet confirmed as learnable; each one's docs page carries an "Unverified environment" mark (the `pyflyt-unverified` directive), and the task of such an environment can still change. The `pyflyt-space` and `pyflyt-info` docs directives take an `:agent:` option for PettingZoo environments whose agents differ.
- `PyFlyt/QuadX-Obstacle-Avoidance-v0` (unverified): fly a quadrotor to a goal through a random field of pillars, observing a depth image from the onboard camera.
- `PyFlyt/QuadX-Platform-Landing-v0` (unverified): land a quadrotor on a platform that translates, heaves, pitches and rolls; `MovingPlatformHandlerConfig` scripts a kinematic body from config.
- `PyFlyt/Multirotor-Waypoints-v0` (unverified): waypoints with a different multirotor each episode, drawn from a pool of Randomizers over the quad-X, hex-X, oct-X, coaxial X8 and Y6 presets.
- `PyFlyt/Multirotor-Rotor-Fault-v0` (unverified): hold a hexarotor at a point after a rotor fault in mid-episode; `MultirotorRotorFaultEnvConfig`, `RotorFaultSampler`.
- `PyFlyt/Fixedwing-Thermal-Soaring-v0` (unverified): an unpowered glider must find thermals and climb to stay in the air.
- `PyFlyt/Quadplane-Transition-v0` (unverified): take off from a pad, fly 2 waypoints wing-borne, land on the pad (`QuadplaneTransitionEnv`, `QuadplaneTransitionEnvConfig`, `QuadplaneTransitionEnvInfo`), and the family base `QuadplaneEnvConfig`.
- `PyFlyt/Rocket-Landing-Wind-v0` (unverified): rocket landing in a power-law shear wind that is drawn again for each episode.
- `PyFlyt/Airship-Station-Keeping-v0` (unverified): hold a thrust-vectored airship at a point in a seeded gusty wind. New airship env family (`AirshipEnvConfig`).
- `MAQuadXFormationEnv` (`ma_quadx_formation_v0`, PettingZoo, unverified): N quadrotors keep the shape of their spawn positions while the formation centre flies through seeded waypoints; shared progress and waypoint terms, a per-agent slot-error term.
- `MAQuadXPursuitEvasionEnv` (`ma_quadx_pursuit_evasion_v0`, PettingZoo, unverified): pursuer quadrotors try to come within a capture radius of one evader quadrotor inside the flight dome. Its config has no `start_pos` / `start_orn`: the env samples the spawn poses.
- `MAQuadXSlungLoadEnv` (`ma_quadx_slung_load_v0`, PettingZoo, unverified): a team of quadrotors carries one payload on rope tethers to a goal; `TetherHandlerConfig`, a rope tether between two bodies, in `PyFlyt.env_base`.
- `MARelayScoutEnv` (`ma_relay_scout_v0`, PettingZoo, unverified): an airship relay and quadrotor scouts score targets only inside the relay's link range.
- `MAQuadXFleetEnvConfig` and `MAQuadXFleetEnv`: the multi-agent QuadX base without spawn poses (vehicle, flight mode, action bounds). `MAQuadXEnvConfig` / `MAQuadXBaseEnv` derive from them and add the fixed `start_pos` / `start_orn`; the pursuit-evasion and relay-scout configs derive from `MAQuadXFleetEnvConfig`.

### Changed

- **Simulation construction**: `Aviary(start_pos, start_orn, drone_type, ...)` is replaced by `AviaryConfig(drones=[...]).instantiate()`. Spawn poses are fields of each vehicle config.
- **Environment construction**: an environment takes a `config` and a `render_mode`, and nothing else. `gymnasium.make(id, config=...)` replaces flat keyword arguments.
- **Environment versions**: the behaviour of every environment changed (see Fixed), so each version goes up by one, and the old ids are not registered:
  - `PyFlyt/QuadX-Hover-v4` -> `PyFlyt/QuadX-Hover-v5`: RGB render; action bounds per flight mode.
  - `PyFlyt/QuadX-Waypoints-v4` -> `PyFlyt/QuadX-Waypoints-v5`: RGB render; action bounds per flight mode.
  - `PyFlyt/QuadX-Gates-v3` -> `PyFlyt/QuadX-Gates-v4`: RGB render; action bounds per flight mode; the `target_deltas` space is a stacked `Sequence` that contains the observation; the gates are coloured through the env's own PyBullet client.
  - `PyFlyt/QuadX-Pole-Balance-v4` -> `PyFlyt/QuadX-Pole-Balance-v5`: RGB render; action bounds per flight mode.
  - `PyFlyt/QuadX-Pole-Waypoints-v4` -> `PyFlyt/QuadX-Pole-Waypoints-v5`: RGB render; action bounds per flight mode.
  - `PyFlyt/QuadX-Ball-In-Cup-v4` -> `PyFlyt/QuadX-Ball-In-Cup-v5`: RGB render; action bounds per flight mode; the success limits are a distance and a speed, not their squares; no camera unless rendering; the typed info keys.
  - `PyFlyt/Fixedwing-Waypoints-v4` -> `PyFlyt/Fixedwing-Waypoints-v5`: RGB render.
  - `PyFlyt/Rocket-Landing-v4` -> `PyFlyt/Rocket-Landing-v5`: RGB render; `throttle_state` tracks the booster throttle; the spawn pose no longer leaks between resets; the bare env randomizes the drop on a `reset` without options.
  - PettingZoo `metadata["name"]`: `ma_quadx_hover` -> `ma_quadx_hover_v3` (action bounds per flight mode) and `ma_fixedwing_team_dogfight` -> `ma_fixedwing_team_dogfight_v3` (`team_win` per team, raw actuator commands without assisted flight, no reward from the `reset`). PyFlyt 1.0 exported these envs as `...EnvV2`.
- `render()` in `rgb_array` mode returns an RGB `(height, width, 3)` `uint8` frame, as Gymnasium expects; it returned RGBA `(height, width, 4)`. The `rgba_cam` observation of the gates env keeps its 4 channels.
- The action bounds of the QuadX environments (Gymnasium and PettingZoo) follow the flight mode, from one table, `QUADX_SETPOINT_KINDS` with `quadx_action_bounds`, and every bound is finite: angles and angular rates in `[-pi, pi]`, thrust and pwm in `[0, 0.8]`, linear velocities in `[-max_setpoint_velocity, max_setpoint_velocity]`, x and y in `[-flight_dome_size, flight_dome_size]` and a height in `[0, flight_dome_size]`. A flight mode with a position or a height needs a finite `flight_dome_size`, or the config raises; a custom flight mode takes the bounds of its mode controller's `setpoint_bounds()`, or the config raises. Actions are not clipped. Before, modes 1 to 7 used the mode-0 box (which capped a mode-7 height at 0.8 m), and the PettingZoo envs used it for mode -1 too.
- A step that ends in a failure (a crash, out of bounds, or another failure termination of the task) returns exactly the failure penalty, applied last over the dense terms and every bonus of that step: `-100` in every environment except the dogfight, which keeps `-1000` for a collision or leaving the dome. Per environment: the QuadX and fixed-wing tasks set `-100` and then added the dense terms of that control step, and a waypoint reached in the same step replaced it with the bonus; the gates env added `-100` for losing the next gate (`-200` with a crash); the ball-in-cup env gave `-500` when the ball hit the vehicle from below (now the failure penalty, `-100`); the rocket landing env had no penalty (now `-100` for a fatal collision, a hard landing or out of bounds); the PettingZoo QuadX hover added `-100` in every control step of the crash, and the dogfight set `-1000` but later control steps and a team win could change it. A waypoint or gate reached in a failing step still counts in the info, not in the reward.
- The ball-in-cup environment mounts its onboard camera only when it renders.
- The simulation of an environment is `env.aviary`; it was `env.env`.
- The PettingZoo environments are named `MAQuadXHoverEnv` and `MAFixedwingDogfightEnv`, without the `V2` suffix.
- `Aviary` owns a PyBullet client instead of being one. Raw PyBullet calls go through `aviary.client`.
- The simulator is reorganized: `PyFlyt.core.abstractions` and `PyFlyt.core.drones` become `PyFlyt.core.components`, `PyFlyt.core.vehicles`, `PyFlyt.core.vehicles.controllers` and `PyFlyt.core.wind`; `Aviary` is defined in `PyFlyt.core.simulation`.
- Components are built from a list of per-element specs (`RotorSpec`, `LiftingSurfaceSpec`, `BoringBodySpec`, `BoosterSpec`, `GimbalSpec`) instead of parallel arrays.
- A custom vehicle is a `DroneConfig` subclass and a `DroneInstance` subclass. It needs no registration.
- A custom wind model is a `WindFieldConfig` subclass and a `WindField` subclass, passed as `AviaryConfig.wind`.
- Invalid parameters raise `pydantic.ValidationError` when a config is built, instead of failing or warning at run time. Unknown fields are rejected.
- Direction vectors are normalized when a config is built, without a warning. A pair of axes that must be orthogonal and is not now raises.
- The `info` of an environment has a fixed set of keys, all present from the first `reset`.
- An unknown key in `reset(options=...)` raises instead of being ignored.
- The bare `RocketLandingEnv` randomizes and accelerates the drop on a `reset` without options, as it already did through `gymnasium.make`.
- `BoringBodies.get_states()` returns an empty array instead of raising `NotImplementedError`.
- `import PyFlyt` is light: the package root exposes `__version__` only.
- Packaging and tooling: uv manages the environment and the lock file; ruff replaces black, isort, flake8, pyupgrade and pydocstyle; pyright and codespell stay.
- Every config and spec a user edits is exported from its package (`PyFlyt.core.components`, `PyFlyt.core.vehicles`, `PyFlyt.core.wind`, `PyFlyt.env_base`, `PyFlyt.gymnasium_envs`, `PyFlyt.pettingzoo_envs`), each with `__all__`.
- A variant family root can no longer be constructed (`ComponentConfig(variant=...)` validated twice); build the member class, or load a dict with `Root.resolve(data)`, which is typed as the root.
- Packaging: SPDX `license = "MIT"` with `license-files`; the setuptools build requirement is bounded; `wheel` is no longer a build requirement.
- `PyFlyt/Rocket-Landing-Wind-v0` makes the plain `RocketLandingEnv`. Its entry point gives a default `RocketLandingEnvConfig` that sets the `wind_randomizer` (read it as `gymnasium.make(id).unwrapped.config`); a `config=` given to `gymnasium.make` replaces it. The wind, the spaces, the config hash and seeded episodes are unchanged.
- `PyFlyt/QuadX-Obstacle-Avoidance-v0` draws the goal in `reset_task`, after the pillars. The goal has the same distribution, but a seeded episode places a different goal than in `2.0.0a1`.
- `MORPHOLOGY_FRAMES` and its builder `morphology_frames()` moved to `PyFlyt.core.vehicles.presets`, and `PyFlyt.core.vehicles` exports the constant; `PyFlyt.gymnasium_envs` still exports it.
- `QuadXWaypointsTaskEnv`, the shared base of the QuadX and multirotor waypoints envs, moved to `PyFlyt.gymnasium_envs.quadx_envs.quadx_waypoints_base_env`.
- The env hooks that return config (`spawn_pose`, `draw_pool_index`, `sample_drone_config`, `sample_wind_config`, `scene_obstacles`; PettingZoo `spawn_poses`, `sample_drone_config`, `configure_drone`, `sample_wind_config`) write no task state; a task sets its episode state in `reset_task`.
- Documentation, after a review by first-time readers: the home page is shorter and shows the Gymnasium snippet first; the install pages say what `>=2.0.0a1` installs; the flight modes page defines `p, q, r` (angles, not body rates), `T`, pwm and the throttle, and says that the height converges in 10 s to 20 s; the Environments page explains the id versions and the `MA` prefix and puts the rules of each environment first; the environment pages lose the repeated episode loop and shared notes, and the QuadX pages say that each multirotor works; a Config table is one list with plain Python types; the glossary shows definitions only; the presets table describes each preset in plain words; a new performance page gives the steps per second from `tools/benchmark.py`.
- Documentation, after a second review by first-time readers: the dev and pre-release banner says that `stable/` is PyFlyt 1.0, a different API, and the install tutorial explains once that PyFlyt 1.0 has the PyPI versions 0.x; the "Next" links of the tutorials offer the environments-only route; the home page has no simulation snippet; the custom environment guide sets a measured info field in `compute_state`, ends a success with a termination, says which flag each built-in env sets, and shows the reward as a sum over the control steps of an agent step; Config tables say what a strict type rejects in place of "no type conversion" and show a default of `pi` as `pi`; the glossary defines drag body, mixer, pwm and throttle; the presets page explains the rotor layout names; the Environments page explains the id versions per task and splits the 12 unverified environments into 8 Gymnasium and 4 PettingZoo; the environment pages keep only the flight mode rows they need, describe `angle_representation="euler"` in one sentence, keep a short quick start, and link the test that holds the scripted policy, or say that the repository does not hold it; each environment card names its id once; the components page lists what PyFlyt does not model; the serialization page says how the golden tests measure the difference between platforms; the hash note says to record the PyFlyt version too.
- Documentation, after a third review by first-time readers and a design review: the banner is one line, and a pre-release folder no longer says what `stable/` holds; a Config table no longer clips its description column on a wide screen, lists a numeric constraint once and drops the strict-type lines; each environment page has the sections Quick start, Observation space, Action space, Reward, Termination and truncation, Info keys, Config, Notes and Verification, in this order, and a docs check holds the order; the QuadX environment pages get their flight mode table from the new `pyflyt-flight-modes` directive, the Config table gives the rates of the default Config, and one "Attitude" row links the vehicle state; the termination tables say "Truncation, not termination" for a success that truncates, and "No key of `info` changes" in place of "none"; the shared rules table says that the failure penalty replaces the other terms of the agent step, and the `pyflyt-info` directive marks a key that an environment never sets (`:unset:`); the fixed-wing pages say that `roll, pitch, yaw` are surface commands, and each environment family says if it clips an action; the waypoint pages give the `target_deltas` bound and the `waypoints` defaults of the environment; `PyFlyt/Rocket-Landing-Wind-v0` links the sections it shares with `PyFlyt/Rocket-Landing-v5`; the Environments page shows the cards first, then the rules, then the id form; the hover thrust explanation moved to the controllers page; the reference pages follow the order of their cards, the env API pages are named "... API", and the performance page says that it has no Linux x86 figure and no comparison with PyFlyt 1.0; the docs checks also hold the environment counts, the cards and the `:alt:` text of a figure.
- The multirotor height loops have a hover-thrust feedforward. In flight modes 1 to 7, `QuadXCascade` adds the hover thrust, the collective command that holds the vehicle's weight at level hover, to the output of its z loops, so the z-velocity integrator carries only the residual. The vehicle computes it once, when it is built, from the simulated body (the mass of every link and the aviary's gravity), its rotors (`thrust_coef`, `max_rpm`, `thrust_unit`) and the thrust column of its mixer, so it holds for every multirotor preset, for the quadplane's lift rotors, and for a vehicle sampled by a `Randomizer`. It leaves out tilt, battery sag, ground effect, rotor faults and a tethered load. A vehicle commanded to hold a height no longer sags below it: `QUADX_CF2X` in mode 7 from `z = 1` to the setpoint `(1, 0, 0, 2)` is at `z = 1.987` after 4 s (was 1.901) and `2.000` after 10 s (was 1.980); in `PyFlyt/QuadX-Hover-v5` flown in mode 7 the lowest height is 0.9996 m for `QUADX_CF2X` (was 0.884 m) and 0.9987 m for `HEX_X` (was 0.818 m). Seeded trajectories in modes 1 to 7 differ from `2.0.0a3` and from 1.0; mode -1 and mode 0 are unchanged. `FlightControllerConfig.instantiate` and `FlightController.__init__` take the hover thrust as a second runtime argument, `instantiate(control_period, hover_thrust)`; a custom flight controller must accept it. New: `DroneInstance.weight()` and `PyFlyt.core.vehicles.multirotor.hover_thrust(mixer, motors, weight)`.
- The environment packages are renamed and split, before the API freeze: `PyFlyt.gym_envs` is now `PyFlyt.gymnasium_envs`, `PyFlyt.pz_envs` is now `PyFlyt.pettingzoo_envs`, and the new package `PyFlyt.env_base` holds what both build on and imports neither Gymnasium nor PettingZoo: `env_config` (`BaseEnvConfig`, `EnvConfig`, `checked_env_config`, `FAILURE_PENALTY`), `env_payloads` (`EnvInfo`, `AircraftEnvInfo`, `ResetOptions`, `parse_reset_options`), `action_bounds` (`QUADX_SETPOINT_KINDS`, `quadx_action_bounds`, `airship_action_bounds`, before in the QuadX and airship Gymnasium bases) and the task handlers in `env_base.utils` (waypoints, moving platform, tether, rotor fault sampler). `PyFlyt.env_base` exports the shared names; `PyFlyt.gymnasium_envs` no longer re-exports them. The two env packages are independent: neither imports the other (an import-linter contract). `WaypointHandler.observation_space` is now `waypoint_observation_space` in `PyFlyt.gymnasium_envs.utils.waypoint_space`, and the PettingZoo QuadX envs build their action space with their own `quadx_action_space`. Gymnasium ids, PettingZoo env names, config hashes and variant names are unchanged. There are no aliases for the old paths; `MIGRATION.md` maps each one.

### Removed

- The 1.0 simulator API: `PyFlyt.core.abstractions`, `PyFlyt.core.drones`, the `QuadX` class, `DroneClass`, and the `Aviary` constructor arguments `start_pos`, `start_orn`, `drone_type`, `drone_type_mappings`, `drone_options`, `wind_type`, `wind_options` and `seed`.
- Vehicle YAML files as the source of vehicle parameters, and the `pyyaml` dependency. The six 1.0 YAML files no longer ship under `PyFlyt/models/vehicles/`.
- `ControlClass` and `DroneClass.register_controller`; use `ModeControllerConfig`.
- Flat keyword arguments on every Gymnasium and PettingZoo environment.
- The `env.env` attribute of the Gymnasium environments.
- The names `MAQuadXHoverEnvV2` and `MAFixedwingDogfightEnvV2`.
- Forwarding of PyBullet functions as `Aviary` attributes.
- `AviaryInitException`.
- `PyFlyt.core.CameraRecorder` and `PyFlyt.core.abstractions.Obstacle`.
- The upper bound `numpy < 2.0`.
- `RocketLandingWindEnv` and `RocketLandingWindEnvConfig` (added in `2.0.0a1`): make `PyFlyt/Rocket-Landing-Wind-v0`, or give a `RocketLandingEnvConfig` a `wind_randomizer`.

### Fixed

- `tools/benchmark.py` failed on the vehicle pool builder `morphology_frames()`; it now skips a builder that does not return one vehicle.
- Motor and booster throttle noise was a single biased draw shared by all actuators; it is now zero-mean and independent per actuator.
- A `Boosters` component with more than one booster failed to broadcast its ignition and thrust arrays; arrays of boosters now work elementwise.
- `Motors.physics_update(rotation=...)`, the gimballed-thrust path, could not be compiled by numba and never ran; the airship is the first vehicle that uses it.
- The height PID loops of the quadrotor kept their integrators across `set_mode`; they are now reset.
- The Gymnasium fixed-wing environments gave flight mode -1 the 4-value action of mode 0, which the vehicle rejected; mode -1 now takes one command per actuator (each surface, then each rotor, with each rotor command mapped from [-1, 1] to [0, 1]).
- The dogfight environment drew the spawn height from the spawn radius bounds, so `spawn_min_height` and `spawn_max_height` had no effect.
- Every Gymnasium and PettingZoo environment truncated an episode 2 agent steps late, on the `max_steps + 2`-th call to `step`; an episode now lasts exactly `max_duration_seconds * agent_hz` agent steps, and the last of them returns the truncation.
- The PettingZoo environments did not zero their action buffers on `reset`, so the first observation of an episode could carry the last action of the previous one.
- In the rocket environments a `reset` with `randomize_drop` overwrote the stored spawn pose, which leaked into later resets without it.
- A config with an infinite or NaN float (the default `flight_dome_size` of the QuadX environments) was written to JSON as `null` and did not load back; such values are now written as `Infinity`, `-Infinity` and `NaN`, and the content hash is unchanged.
- `check_numpy` returned before its check and never warned; it now warns when PyBullet was built without numpy support.
- The documented `Randomizer` example used the rule path `rotors.*.thrust_coef`, which raises; the docstring and the scalar-leaf error message now name the real path `rotors.rotors.*.thrust_coef`.
- The `CameraConfig.resolution` docstring said `[width, height]`; the code has always used `(height, width)`, and the docstring now says so.
- An unparametrized `Randomizer(base=...)` did not load back from `model_dump_json()`; its `base` now loads through the family that registers its `variant`.
- `replace` rebuilt a nested model from class defaults when given a partial dict (it now raises `TypeError` naming `cfg.replace({"x": cfg.x.replace({...})})`), and re-normalized untouched `UnitVec3` fields, changing their bits and the hash; untouched fields are now kept bit-identical.
- Re-running a config class definition (a notebook cell) raised `ConfigRegistrationError`; it now replaces its earlier registration. Two different classes with one variant still raise.
- `Aviary.set_armed`, `set_mode`, `set_setpoint` and `set_all_setpoints` accept any sequence, check the whole call before changing any drone, and raise errors naming the drone, the expected setpoint shape for its mode and what was received (a tuple no longer arms every drone).
- Every env raises `TypeError` naming its config class when `config` is a dict or another env's config, instead of failing later or running the wrong task.
- An env config rejects a spawn pose set on a vehicle of `vehicle_pool` (the env overrode it silently) and a `flight_mode` the vehicle does not implement (it failed only at `reset`).
- The Gymnasium envs report `metadata["render_fps"]` as their `agent_hz` instead of a fixed 30.
- The PettingZoo envs pass PettingZoo's `parallel_api_test` unpatched: an unknown reset-option key is ignored at the PettingZoo boundary (the Gymnasium envs stay strict). Their `render_mode` type now admits `"human"` only, as the runtime does.
- `FlattenWaypointEnv` validates `context_length` as a positive integer.
- QuadX-Gates raised `IndexError` when the last gate was passed.
- In the three waypoint envs, a waypoint reached in the step that crashed replaced the crash penalty with the waypoint bonus.
- The QuadX action spaces had infinite bounds for velocities, positions and heights, which breaks RL libraries that rescale actions.
- The dogfight `team_win` and `damage_per_hit` docstrings now describe what the code does.
- The dogfight gave `team_win` per agent index: with two planes per team, one downed opponent won the episode for one agent. Each agent of a team now wins when every opponent is down.
- The rocket environments read the fuel ratio as `throttle_state`; they now read the booster throttle.
- The `target_deltas` space of the gates environment was a `Sequence` without `stack=True`, so `observation_space.contains(obs)` was false.
- The QuadX action space ignored the flight mode for modes 1 to 7 (Gymnasium) and for every mode (PettingZoo).
- The dogfight with `assisted_flight=False` took 6 action values but kept the aircraft in mode 0, which read 4 of them; it now sets mode -1, one command per actuator.
- The ball-in-cup environment mounted a camera that nothing read.
- The ball-in-cup success check compared `goal_reach_distance` and `goal_reach_velocity` with squared norms; it now compares distances. The dense reward is unchanged.
- The first step of a dogfight episode reported the rewards of the reset's settling steps.
- `render()` in `rgb_array` mode returned an RGBA frame.
- The golden regression tests compared floats bitwise on every Linux x86_64 host, so a different compiler (GCC 14 on GitHub CI, max difference 9.99e-14) failed them; they now compare floats with `rtol = atol = 1e-11` on every platform, and `PYFLYT_GOLDEN_EXACT=1` opts in to bitwise on the capture machine.
- In `2.0.0a2`, `gymnasium.make("PyFlyt/Rocket-Landing-Wind-v0", config=None)` gave the still-air default, because the explicit `None` replaced the config in the registration kwargs. The id now has an entry point that builds its own default when `config` is `None`, so `config=None` and no `config` give the same wind default for every id, and the registration holds no config: `gymnasium.spec(id).to_json()` works for every PyFlyt id.
- In `2.0.0a2`, a config that holds a parametrized generic class, such as `Randomizer[MultirotorConfig]` in `vehicle_pool` or `Randomizer[AnyWindFieldConfig]` in `wind_randomizer`, could not be pickled with plain `pickle`. Every config now pickles with every protocol from 2: it stores the class (a parametrized class as its origin and type arguments) and the fields that were set, and loading validates them, so an unknown field raises. The loaded config is frozen and has the same hash and classes. An env built through `gymnasium.make` with such a config runs in a `gymnasium.vector.AsyncVectorEnv` with the `spawn` start method.
- In `2.0.0a3`, every new `Aviary`, so every env reset, printed `argv[0]=` to stdout from PyBullet's C code. The `Aviary` now connects without an options string, which prints nothing; the connection is otherwise the same. The one `pybullet build time: ...` line that PyBullet prints to stderr when it is first imported remains.
- The field descriptions of the env configs now give `flight_dome_size` its meaning on every env: the radius in metres of a sphere centred on the origin; a vehicle farther than this from the origin ends its episode as a failure (`out_of_bounds`). The QuadX action bounds say what the thrust and pwm values are: a pwm is a rotor's throttle as a fraction of its `max_rpm`, and the thrust of flight mode 0 is on the same scale.
- In `2.0.0a3`, the info that `reset` returned in `MAQuadXFormationEnv` (`slot_error`, `centre_distance`) and `MAQuadXPursuitEvasionEnv` (`evader_distance`) held the default `0.0`, because these fields were written only by the per-agent results hook, which runs in `step`. Both envs now write them at the end of `reset` from the settled state; observations, rewards and terminations are unchanged. Every Gymnasium env already measured its info fields at reset. The base hooks now say where a measured info field goes: `compute_state` in a Gymnasium env, an `end_reset` override in a PettingZoo env.
- Field descriptions and docstrings: `world_scale` scales the ground plane only (200 m x 200 m at 1.0, top face at z = 0); `BoringBodySpec.drag_coefs` (dimensionless) and `normal_areas` (m^2) are per body axis, with the drag force they produce; "simulation step" and "env step" are now "control step" and "agent step"; the presets say what they are instead of "twin of 1.0's" and "SpaceX-style".

[2.0.0]: https://github.com/jjshoots/PyFlyt/compare/master...v2
