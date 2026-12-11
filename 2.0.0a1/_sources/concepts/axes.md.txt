# Axis conventions

PyFlyt uses 2 reference frames: the ground frame and the body frame.

```{figure} ../_static/img/duck_frame.png
:alt: A duck with three arrows for the body frame, above a floor with three arrows for the ground frame.
:width: 70%

The ground frame (subscript `G`) and the body frame (subscript `B`).
```

Both frames follow the [ENU convention](https://en.wikipedia.org/wiki/Axes_conventions).

| Frame | X | Y | Z |
| --- | --- | --- | --- |
| Ground frame | East | North | Up |
| Body frame | Out of the front of the vehicle | Out of the left of the vehicle | Up, out of the top of the vehicle |

The ground frame does not move.
The body frame moves and turns with the vehicle.

## Where each frame appears

The state of a vehicle uses both frames:

- The angular velocity and the linear velocity are in the body frame.
- The orientation and the position are in the ground frame.

A wind velocity is in the ground frame.
Each flight mode states the frame of its setpoint. See the [flight modes](../reference/flight_modes) page.
