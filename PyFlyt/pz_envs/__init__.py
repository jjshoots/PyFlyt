"""PyFlyt's PettingZoo environments.

Every env is built from one config and a render mode::

    env = MAQuadXHoverEnv(MAQuadXHoverEnvConfig(sparse_reward=True))

which is the same as ``MAQuadXHoverEnvConfig(sparse_reward=True).instantiate()``.
"""

from PyFlyt.pz_envs.fixedwing_envs.ma_fixedwing_base_env import MAFixedwingEnvConfig
from PyFlyt.pz_envs.fixedwing_envs.ma_fixedwing_dogfight_env import (
    DogfightEnvInfo,
    MAFixedwingDogfightEnv,
    MAFixedwingDogfightEnvConfig,
)
from PyFlyt.pz_envs.ma_base_env import MAEnvConfig, MARenderMode
from PyFlyt.pz_envs.quadx_envs.ma_quadx_base_env import MAQuadXEnvConfig
from PyFlyt.pz_envs.quadx_envs.ma_quadx_hover_env import (
    MAQuadXHoverEnv,
    MAQuadXHoverEnvConfig,
)

__all__ = [
    "DogfightEnvInfo",
    "MAEnvConfig",
    "MAFixedwingDogfightEnv",
    "MAFixedwingDogfightEnvConfig",
    "MAFixedwingEnvConfig",
    "MAQuadXEnvConfig",
    "MAQuadXHoverEnv",
    "MAQuadXHoverEnvConfig",
    "MARenderMode",
]
