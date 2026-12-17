"""Environment whose base is driven by a pluggable disturbance mode.

The base is a mocap body welded to the arm's mount, so the motion is
kinematic: prescribed, repeatable, and independent of what the arm does.  What
the base does is delegated to :mod:`shaky.motion`, so adding a disturbance
never touches the physics here.
"""

from __future__ import annotations

import types

import mujoco
import numpy as np

import mj_env.env as env_mod
from mj_env.env import SO101TabletopEnv

from . import scene
from .motion import BaseMotion, Circle, Push, Still, Sway, from_spec  # noqa: F401

__all__ = ["make_env", "BaseMotion", "Still", "Sway", "Push", "Circle", "from_spec"]


def make_env(*, motion: BaseMotion | None = None, **env_kwargs):
    """Tabletop env whose base follows ``motion`` (no motion by default)."""
    model = scene.build_model()
    original = env_mod.build_model
    env_mod.build_model = lambda scene_xml=None: model
    try:
        env = SO101TabletopEnv(max_episode_steps=10_000, render_mode=None,
                               **env_kwargs)
    finally:
        env_mod.build_model = original

    env._base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    env._mount_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, scene.MOUNT)
    env._nominal = np.asarray(scene.NOMINAL_POSITION, dtype=float)
    env.motion = motion or BaseMotion()
    env._set_mount = types.MethodType(_set_mount, env)
    env._place = types.MethodType(_place_base, env)
    env._base_pose_at = types.MethodType(_base_pose_at, env)
    env.reset = types.MethodType(_reset, env)
    env.step = types.MethodType(_step, env)
    return env


def _set_mount(self, position: np.ndarray, quaternion: np.ndarray) -> None:
    index = int(self.model.body_mocapid[self._mount_id])
    self.data.mocap_pos[index] = np.asarray(position, dtype=float)
    self.data.mocap_quat[index] = np.asarray(quaternion, dtype=float)


def _place_base(self, position: np.ndarray, quaternion: np.ndarray) -> None:
    """Put both the base and its mount at ``pose`` without an initial yank."""
    self.data.qpos[0:3] = position
    self.data.qpos[3:7] = quaternion
    self._set_mount(position, quaternion)
    mujoco.mj_forward(self.model, self.data)


def _base_pose_at(self, t: float):
    offset, quaternion = self.motion.pose(float(t))
    return self._nominal + np.asarray(offset, dtype=float), np.asarray(quaternion)


def _reset(self, **kwargs):
    observation, info = SO101TabletopEnv.reset(self, **kwargs)
    self.motion.reset(self.np_random)
    position, quaternion = self._base_pose_at(0.0)
    self._place(position, quaternion)
    return self._observation(), self._info()


def _step(self, action, **kwargs):
    position, quaternion = self._base_pose_at(float(self.data.time))
    self._set_mount(position, quaternion)
    return SO101TabletopEnv.step(self, action, **kwargs)
