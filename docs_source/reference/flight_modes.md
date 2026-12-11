# Flight modes and state

A flight mode selects the meaning of the setpoint of a vehicle.
`aviary.set_mode` selects the flight mode and `aviary.set_setpoint` gives the setpoint.
`config.builtin_modes()` returns the built-in flight modes of a vehicle Config.

## Multirotor

The `QuadXCascadeConfig` flight controller supplies flight modes 0 to 7. Each multirotor preset uses it.

| Flight mode | Setpoint | Meaning |
| --- | --- | --- |
| `-1` | 1 value for each rotor | The pwm of each rotor |
| `0` | `vp, vq, vr, T` | Angular velocities, thrust |
| `1` | `p, q, r, vz` | Angles, vertical velocity |
| `2` | `vp, vq, vr, z` | Angular velocities, height |
| `3` | `p, q, r, z` | Angles, height |
| `4` | `u, v, vr, z` | Horizontal velocity in the body frame, yaw rate, height |
| `5` | `u, v, vr, vz` | Horizontal velocity in the body frame, yaw rate, vertical velocity |
| `6` | `vx, vy, vr, vz` | Horizontal velocity in the ground frame, yaw rate, vertical velocity |
| `7` | `x, y, r, z` | Position, yaw, height |

In PyFlyt, `p`, `q` and `r` are the roll angle, the pitch angle and the yaw angle, in rad.
They are not body rates. In much of the aerospace literature, `p`, `q` and `r` are the body rates: here, the body rates are `vp`, `vq` and `vr`.
`vp`, `vq` and `vr` are the angular velocities about the axes of the body frame, in rad/s.
`T` is the thrust command, on the scale of the pwm: `0` is no thrust and `1` is full thrust. It has no unit.
The {term}`pwm` of a rotor is its command, a fraction of `max_rpm` from `0` to `1`. The thrust of a rotor goes as the square of its rpm.
The {term}`throttle` of a rotor is its output. It follows the pwm with a delay, the time constant `tau` of the rotor, and with noise. The auxiliary state holds it.
In flight modes 0 to 7, the controller mixes `T` and the attitude commands into one pwm for each rotor. Then it keeps each pwm in `[0.05, 1]`.
`u` and `v` are the velocities along the x axis and the y axis of the body frame, in m/s. `vx`, `vy` and `vz` are velocities in the ground frame, in m/s. `x`, `y` and `z` are positions in the ground frame, in m.
If a `MultirotorConfig` has `controller=None`, it has flight mode `-1` only.

In flight modes 1 to 7, the height controller adds the hover thrust to its output.
The hover thrust is the value of `T` that holds the weight of the vehicle when the vehicle is level.
The vehicle calculates it from the mass of its body, the gravity and its rotors, when the Aviary builds the vehicle.
Thus the vehicle does not fall below a height setpoint at the start.
For example, `QUADX_CF2X` in flight mode 7 with the setpoint `(1, 0, 0, 2)` is near `(1.10, 0.00, 1.99)` after 4 s and near `(1.00, 0.00, 2.00)` after 10 s.
The hover thrust does not include the tilt, the battery, the ground effect, a rotor fault or a load on a tether. The integral term of the height controller corrects these.

### Action bounds of the QuadX environments

In a QuadX environment, the action is the setpoint of the flight mode.
`QUADX_SETPOINT_KINDS` in `PyFlyt.gym_envs.quadx_envs.quadx_base_env` gives the kind of each value.
`quadx_action_bounds` changes each kind into a finite bound.
The Gymnasium and the PettingZoo QuadX environments use the same table.

| Kind | Low | High |
| --- | --- | --- |
| Angle or angular rate | `-pi` | `pi` |
| Thrust or pwm | `0` | `0.8` |
| Linear velocity | `-max_setpoint_velocity` | `max_setpoint_velocity` |
| Horizontal position `x` or `y` | `-flight_dome_size` | `flight_dome_size` |
| Height `z` | `0` | `flight_dome_size` |

The thrust bound `0.8` is the same as in PyFlyt 1.0. In flight mode `-1`, a pwm of `0.8` gives `0.64` of the full thrust of the rotor.
The default `max_setpoint_velocity` is `pi` m/s, the same bound as PyFlyt 1.0.
If a flight mode has a position or a height, the Config must have a finite `flight_dome_size`.
If not, the Config raises a `ValueError`.
The environment does not clip an action to its bounds.

## Quadplane

On the quadplane, flight modes 0 to 7 control the 4 lift rotors only.
They have the same setpoints as the multirotor flight modes.

Flight mode `-1` accepts 1 command for each actuator.
The order is: lift rotors, cruise rotor, surfaces.
`QUADPLANE_DEFAULT` has 10 actuators.

## Fixed-wing

| Flight mode | Setpoint |
| --- | --- |
| `-1` | 1 command for each actuator, each in `[-1, 1]`. The surfaces come first and the motor comes last. The presets have 6 actuators. |
| `0` | `roll, pitch, yaw, thrust`. The `actuation_map` field maps these values to the actuators. |

## Rocket

The rocket has flight mode `0` only. The setpoint has 7 values.
The finlets are the 4 small fins near the top of the rocket. The booster is the main engine at the bottom. The gimbal tilts the booster.

| Index | Meaning | Range |
| --- | --- | --- |
| 0, 1 | Finlet deflection for a force along x and along y | `[-1, 1]` |
| 2 | Finlet deflection for a rotation about the long axis of the rocket | `[-1, 1]` |
| 3 | Booster ignition | `[0, 1]` |
| 4 | Booster throttle | `[0, 1]` |
| 5, 6 | Booster gimbal, axis 1 and axis 2 | `[-1, 1]` |

## Airship

| Flight mode | Setpoint |
| --- | --- |
| `-1` | The pwm of each thruster, then the tilt of each thruster. Each value is in `[-1, 1]`. |
| `0` | `forward, yaw, climb`, each in `[-1, 1]`: common thrust, differential thrust, thruster tilt. |

## Custom flight modes

A mode controller adds one flight mode to a vehicle.
The [controllers page](../concepts/controllers) explains mode controllers.
In a QuadX environment, the action bounds of a custom flight mode come from `setpoint_bounds()` of its mode controller Config.
If `setpoint_bounds()` returns `None`, the environment Config raises a `ValueError`.

## State

`aviary.state(i)` returns the state of vehicle `i`. It is a `(4, 3)` array.
`vehicle.state` holds the same array.

| Row | Content | Frame |
| --- | --- | --- |
| 0 | Angular velocity, in rad/s | Body frame |
| 1 | Orientation as Euler angles (roll, pitch, yaw), in rad | Ground frame |
| 2 | Linear velocity, in m/s | Body frame |
| 3 | Position, in m | Ground frame |

## Auxiliary state

`aviary.aux_state(i)` returns the auxiliary state of vehicle `i`.
The vehicle joins the state of each of its components, in the order of its component list.

| Vehicle | Auxiliary state | Size for the preset |
| --- | --- | --- |
| Multirotor | The throttle of each rotor | 4 for `QUADX_CF2X` |
| Fixed-wing | The actuation of each surface, then the motor throttle | 6 |
| Rocket | The actuation of each finlet. Then the ignition, the fuel ratio and the throttle of the booster. Then 2 gimbal angles. | 9 |
| Quadplane | The throttle of each lift rotor and of the cruise rotor, then the actuation of each surface | 10 |
| Airship | The throttle of each thruster, then 2 angles for each gimbal | 6 |

```python
from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import AIRSHIP_DEFAULT, QUADPLANE_DEFAULT, ROCKET_DEFAULT

aviary = AviaryConfig(
    drones=[
        ROCKET_DEFAULT.with_pose(start_pos=(0.0, 0.0, 50.0)),
        AIRSHIP_DEFAULT.with_pose(start_pos=(20.0, 0.0, 15.0)),
        QUADPLANE_DEFAULT.with_pose(start_pos=(40.0, 0.0, 15.0)),
    ]
).instantiate()
aviary.step()

print(list(ROCKET_DEFAULT.builtin_modes()))  # [0]
print([aviary.aux_state(i).shape for i in range(3)])  # [(9,), (6,), (10,)]
print(aviary.state(0).shape)  # (4, 3)
aviary.disconnect()
```
