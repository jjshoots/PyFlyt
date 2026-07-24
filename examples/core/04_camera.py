"""Spawn a single drone with an onboard camera and read its images.

A camera is a sensor that lives directly on the drone config: attach a
``CameraConfig`` and the instance exposes ``rgbaImg`` / ``depthImg`` / ``segImg``,
refreshed every ``fps`` steps. Capping ``fps`` below the control rate keeps the
sim fast (see https://github.com/jjshoots/PyFlyt/pull/43).
"""

from PyFlyt.core import AviaryConfig
from PyFlyt.core.vehicles import QUADX_CF2X
from PyFlyt.core.vehicles.camera import CameraConfig

# attach a camera to a copy of the preset: 110-degree FOV, 30-degree uptilt, 30 fps
drone = QUADX_CF2X.model_copy(
    update={
        "camera": CameraConfig(
            fps=30,
            angle_degrees=30.0,
            FOV_degrees=110.0,
        )
    }
)

# environment setup
env = AviaryConfig(drones=[drone], render=False).instantiate()

# set to velocity control (mode 6: vx, vy, yaw-rate, vz)
env.set_mode(6)

# simulate for 100 steps to let a few frames render
for i in range(100):
    env.step()

# grab the camera images off the drone instance
RGBA_img = env.drones[0].rgbaImg
DEPTH_img = env.drones[0].depthImg
SEG_img = env.drones[0].segImg
print("rgba:", RGBA_img.shape, "depth:", DEPTH_img.shape, "seg:", SEG_img.shape)

env.disconnect()

# display them (headless-safe: only if matplotlib is present)
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.imshow(RGBA_img)
    # plt.show()
    plt.imshow(DEPTH_img[..., 0])
    # plt.show()
    plt.imshow(SEG_img[..., 0])
    # plt.show()  # uncomment any of the above for an interactive window
except ImportError:
    print("matplotlib not installed; skipping display.")
