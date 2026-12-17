"""Base-aware IK helpers for the desk pick-and-place task."""
from __future__ import annotations

import contextlib

import mujoco
import numpy as np
from spatialmath import SE3, SO3

from mj_env.scripts import scripted_pick as sp
from mj_env.scripts.scripted_pick import GraspSolver, _POSITION_TOLERANCE


class BaseAwareSolver(GraspSolver):
    """``GraspSolver`` whose scratch model carries the current base pose."""

    def __init__(self, model, env) -> None:
        super().__init__(model)
        self.env = env
        joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "base_free"
        )
        self._base_qpos = int(model.jnt_qposadr[joint])

    def site_rotation(self, q: np.ndarray) -> np.ndarray:
        self._scratch.qpos[:] = self._model.qpos0
        self._scratch.qpos[0:7] = self.env.data.qpos[0:7]
        self._scratch.qpos[self._arm_qpos] = q
        mujoco.mj_kinematics(self._model, self._scratch)
        return self._scratch.site_xmat[self._site_id].reshape(3, 3).copy()

    def aperture_centre(self, q: np.ndarray, offset: np.ndarray) -> np.ndarray:
        self._scratch.qpos[:] = self._model.qpos0
        self._scratch.qpos[0:7] = self.env.data.qpos[0:7]
        self._scratch.qpos[self._arm_qpos] = q
        mujoco.mj_kinematics(self._model, self._scratch)
        rotation = self._scratch.site_xmat[self._site_id].reshape(3, 3)
        return (self._scratch.site_xpos[self._site_id] + rotation @ offset).copy()


@contextlib.contextmanager
def base_aware_ik(env):
    """Solve ``scripted_pick``'s world poses in the base frame instead."""
    def solve(arm, point, psi, q0):
        pose_world = SE3(*np.asarray(point, dtype=float)) * SE3.Ry(np.pi) * SE3.Rz(psi)
        rotation = env.data.xmat[env._base_id].reshape(3, 3)
        # The weld leaves ~1e-3 of numerical noise in the base rotation, which
        # spatialmath rejects as "not orthonormal"; check=False keeps it.
        base_pose = SE3.Rt(SO3(_orthonormal(rotation)), env.data.qpos[0:3])
        pose_base = base_pose.inv() * pose_world
        limits = arm.joint_limits
        seed = np.clip(np.asarray(q0, dtype=float),
                       limits[:, 0] + 1e-8, limits[:, 1] - 1e-8)
        for mode in ("soft_orientation", "auto_soft_axis"):
            result = arm.inverse_pose(pose_base, q0=seed, mode=mode, return_result=True)
            if result.success and result.position_error_norm < _POSITION_TOLERANCE:
                return np.asarray(result.q, dtype=float)
        return None

    original = sp.solve_top_down
    sp.solve_top_down = solve
    try:
        yield
    finally:
        sp.solve_top_down = original


def _orthonormal(rotation: np.ndarray) -> np.ndarray:
    """Project a slightly noisy rotation onto SO(3).

    The weld holds the base to its mount through a constraint, so the base
    rotation carries ~1e-3 of solver noise.  spatialmath refuses anything that
    is not orthonormal to machine precision, and rightly so -- so project.
    """
    u, _, vt = np.linalg.svd(rotation)
    clean = u @ vt
    if np.linalg.det(clean) < 0:
        clean[:, -1] *= -1.0
    return clean
