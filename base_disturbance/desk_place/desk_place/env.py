"""Desk pick-and-place environment, modelled on the real SO-101 recordings."""

from __future__ import annotations

import types
from pathlib import Path

import mujoco
import numpy as np

import mj_env.env as env_mod
from mj_env.env import SO101TabletopEnv

from . import scene as scene_mod

SCENE_XML = Path(__file__).with_name("scene.xml")
CUBE_BODY = "cube_red"
MAT_GEOM = "place_mat"

#: Mat footprint in world coordinates, measured from the compiled model.
MAT_CENTRE = np.array([0.25, -0.12])
MAT_HALF = np.array([0.10, 0.08])

#: Where the cube starts: in front of the mat, inside the arm's reach.
CUBE_START = np.array([0.25, 0.08])


def make_env(*, image_size=(480, 640), motion=None, **kwargs):
    if motion is None:
        env = SO101TabletopEnv(
            scene_xml=SCENE_XML,
            prop_bodies=(CUBE_BODY,),
            target_object=CUBE_BODY,
            image_size=image_size,
            **kwargs,
        )
    else:
        model = scene_mod.build_model()
        original = env_mod.build_model
        env_mod.build_model = lambda scene_xml=None: model
        try:
            env = SO101TabletopEnv(
                scene_xml=SCENE_XML,
                prop_bodies=(CUBE_BODY,),
                target_object=CUBE_BODY,
                image_size=image_size,
                **kwargs,
            )
        finally:
            env_mod.build_model = original
        env.motion = motion
        env._base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        env._mount_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, scene_mod.MOUNT)
        env._nominal = np.asarray(scene_mod.NOMINAL_POSITION, dtype=float)
        env._set_mount = types.MethodType(_set_mount, env)
        env._base_pose_at = types.MethodType(_base_pose_at, env)
        env._place_base = types.MethodType(_place_base, env)
        env.reset = types.MethodType(_reset, env)
        env.step = types.MethodType(_step, env)
    env._cube_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, CUBE_BODY)
    env._cube_joint = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{CUBE_BODY}_free"
    )
    env._cube_qadr = int(env.model.jnt_qposadr[env._cube_joint])
    env.place_cube = types.MethodType(_place_cube, env)
    env.cube_on_mat = types.MethodType(_cube_on_mat, env)
    return env


def _set_mount(self, position: np.ndarray, quaternion: np.ndarray) -> None:
    index = int(self.model.body_mocapid[self._mount_id])
    self.data.mocap_pos[index] = np.asarray(position, dtype=float)
    self.data.mocap_quat[index] = np.asarray(quaternion, dtype=float)


def _base_pose_at(self, t: float):
    offset, quaternion = self.motion.pose(float(t))
    return self._nominal + np.asarray(offset, dtype=float), np.asarray(quaternion)


def _place_base(self, position: np.ndarray, quaternion: np.ndarray) -> None:
    self.data.qpos[0:3] = position
    self.data.qpos[3:7] = quaternion
    self._set_mount(position, quaternion)
    mujoco.mj_forward(self.model, self.data)


def _reset(self, **kwargs):
    observation, info = SO101TabletopEnv.reset(self, **kwargs)
    self.motion.reset(self.np_random)
    position, quaternion = self._base_pose_at(0.0)
    self._place_base(position, quaternion)
    return self._observation(), self._info()


def _step(self, action, **kwargs):
    position, quaternion = self._base_pose_at(float(self.data.time))
    self._set_mount(position, quaternion)
    return SO101TabletopEnv.step(self, action, **kwargs)


def _place_cube(self, position=None, yaw: float = 0.0) -> np.ndarray:
    """Put the cube at a known spot instead of the random spawn."""
    xy = CUBE_START if position is None else np.asarray(position, dtype=float)
    self.data.qpos[self._cube_qadr:self._cube_qadr + 3] = [xy[0], xy[1], 0.015]
    self.data.qpos[self._cube_qadr + 3:self._cube_qadr + 7] = [
        float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))
    ]
    self.data.qvel[self.model.jnt_dofadr[self._cube_joint]:
                   self.model.jnt_dofadr[self._cube_joint] + 6] = 0.0
    mujoco.mj_forward(self.model, self.data)
    return np.asarray(self.data.xpos[self._cube_id], dtype=float)


def _cube_on_mat(self, *, tolerance: float = 0.005) -> bool:
    """True when the cube is resting inside the mat footprint."""
    position = np.asarray(self.data.xpos[self._cube_id], dtype=float)
    inside = np.all(np.abs(position[:2] - MAT_CENTRE) <= MAT_HALF - tolerance)
    height = position[2] < 0.05
    return bool(inside and height)
