# Use cameras and render headless

This guide shows how to get images from a simulation and from an environment with no display.

PyFlyt makes images in 2 ways.
The PyBullet window needs a display.
A camera does not: a headless simulation renders the camera images in software.
Each snippet on this page runs headless.
The snippets of this page run in order as one script.

## Add a camera to a vehicle

1. Make a `CameraConfig`.
2. Put it in the `camera` field of the vehicle Config.
3. Step the Aviary and read the images from the live vehicle.

```python
import numpy as np

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X, CameraConfig

camera = CameraConfig(
    fps=30,  # must divide the physics rate; None captures on every physics step
    resolution=(96, 128),  # (height, width)
    FOV_degrees=110.0,
    angle_degrees=20.0,  # tilted up by 20 degrees
)
vehicle_config = QUADX_CF2X.replace({"camera": camera})

aviary = AviaryConfig(drones=[vehicle_config], render=False).instantiate()
aviary.set_mode(7)
for _ in range(30):
    aviary.step()

vehicle = aviary.drones[0]
print(vehicle.rgbaImg.shape)  # (96, 128, 4)
print(vehicle.depthImg.shape)  # (96, 128, 1)
print(vehicle.segImg.shape)  # (96, 128, 1)
aviary.disconnect()
```

The vehicle updates `rgbaImg`, `depthImg` and `segImg` at the `fps` of the camera.
Each pixel of `segImg` holds the id of the PyBullet body that it shows.

The render operation is the slowest part of a physics step.
Keep `fps` and `resolution` as low as the task permits.

```{pyflyt-config} PyFlyt.core.vehicles.CameraConfig
```

## Capture an image at a time that you select

1. Get the live camera from `vehicle.camera`.
2. Call `capture_image()`. It renders immediately and ignores `fps`.

```python
chase = CameraConfig(position_offset=(-1.0, 0.0, 0.5), is_tracking_camera=True)
aviary = AviaryConfig(drones=[QUADX_CF2X.replace({"camera": chase})]).instantiate()

camera = aviary.drones[0].camera
assert camera is not None
rgba, depth, segmentation = camera.capture_image()
print(rgba.shape, rgba.dtype)
aviary.disconnect()
```

## Get frames from an environment

1. Instantiate the environment with `render_mode="rgb_array"`. No window opens.
2. Call `env.render()` after each agent step. It returns one frame.

```python
from PyFlyt.gymnasium_envs import QuadXHoverEnvConfig

config = QuadXHoverEnvConfig(render_resolution=(240, 320))
env = config.instantiate(render_mode="rgb_array")
env.reset(seed=0)

frames = []
for _ in range(10):
    env.step(env.action_space.sample())
    frames.append(env.render())

print(len(frames), frames[0].shape, frames[0].dtype)  # 10 (240, 320, 3) uint8
env.close()
```

The frame comes from the camera on the vehicle, at `render_resolution`.
The frame is an RGB image: red, green and blue, with no alpha channel.
The `camera` field of the environment Config sets the position of that camera.
For example, the pole environments move the camera back, thus the pole is in view.

```python
from PyFlyt.core.vehicles import CameraConfig

behind = CameraConfig(position_offset=(-2.0, 0.0, 0.5), is_tracking_camera=True)
env = QuadXHoverEnvConfig(camera=behind).instantiate(render_mode="rgb_array")
env.reset(seed=0)
print(env.render().shape)
env.close()
```

Do not set the `fps` of the camera of an environment. The environment Config rejects a camera with an `fps`.
The environment captures one image for each agent step.

To record a video, wrap the environment in `RecordVideo` from Gymnasium. It calls `render()` and needs `moviepy`.

## Use images as observations

`PyFlyt/QuadX-Gates-v4` observes through the camera on the vehicle.
Its observation has an `rgba_cam` entry with the channels first.
The `resolution` of the `camera` field sets its size.

```python
from PyFlyt.gymnasium_envs import QuadXGatesEnvConfig

config = QuadXGatesEnvConfig(camera=CameraConfig(angle_degrees=15.0, resolution=(64, 64)))
env = config.instantiate()
observation, info = env.reset(seed=0)
print(observation["rgba_cam"].shape, observation["rgba_cam"].dtype)  # (4, 64, 64) uint8
env.close()
```

## Run on a machine with no display

- A simulation is headless unless you open the PyBullet window. No snippet on this page needs a display.
- Image capture is fast only if PyBullet has numpy support. [Install PyFlyt](../tutorials/installation) shows how to examine this.
- The PyBullet window needs a display.
- On a headless Linux machine, use a virtual display: `xvfb-run -a python my_script.py`.
- Xvfb does not work for the PyBullet window on macOS.
- The tests of PyFlyt are headless. A test that opens the PyBullet window has the `gui` mark and runs only with `pytest --gui`.
