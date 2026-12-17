"""The pick expert, re-solved every control step.

``scripted_pick`` solves the whole trajectory once, in the world frame, and
then glides between joint targets.  That is exactly right while the base is
bolted down and exactly wrong once it moves: the joint targets were computed
for one base pose, so a swaying base carries the gripper away from the object.

Two changes make it base-proof:

* every IK solve happens in the base frame (``base_aware_ik``);
* the target is re-solved on *every* control step against the base pose of
  that moment (``run_episode`` below), instead of ramping cached joints.

With a static base this reduces to the original behaviour; with a swaying one
it turns the open-loop script into a servo.
"""

from __future__ import annotations

import contextlib

import mujoco
import numpy as np
from spatialmath import SE3, SO3

import mj_env.scene as scene_mod
from mj_env.scripts import scripted_pick as sp
from mj_env.scripts.scripted_pick import (
    _POSITION_TOLERANCE,
    GraspSolver,
    PickTuning,
    grasp_axis_yaw,
    ik_seed,
    randomize_initial_arm,
)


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


def _phase_plan(tuning: PickTuning, grasp_point: np.ndarray) -> list[tuple[str, int]]:
    """The original waypoint schedule, as (phase, control steps)."""
    return [
        ("hover", tuning.steps_hover),
        ("reach", tuning.steps_reach),
        ("descend", tuning.steps_descend),
        ("close", tuning.steps_close),
        ("lift", tuning.steps_lift),
        ("hold", tuning.steps_hold),
    ]


def _target_for(phase: str, grasp_tcp: np.ndarray, tuning: PickTuning) -> np.ndarray:
    if phase == "hover":
        return np.array([grasp_tcp[0], grasp_tcp[1], tuning.hover_height])
    if phase == "reach":
        return grasp_tcp + np.array([0.0, 0.0, tuning.approach_height])
    if phase in ("descend", "close"):
        return grasp_tcp
    return grasp_tcp + np.array([0.0, 0.0, tuning.lift_height])


def run_episode(
    env,
    solver: BaseAwareSolver,
    *,
    seed: int | None,
    target: str,
    tuning: PickTuning | None = None,
    randomize_arm: bool = True,
    on_frame=None,
) -> dict:
    """One full pick, with the IK re-solved against the live base pose."""
    tuning = tuning or PickTuning()
    _, info = env.reset(seed=seed, options={"target_object": target})
    initial_q = (randomize_initial_arm(env, seed) if randomize_arm
                 else np.asarray(scene_mod.HOME_QPOS, dtype=float))

    # Same provenance fields the undisturbed collector records in its
    # manifest, captured before anything moves.
    initial_info = env._info()
    initial_target_position = np.asarray(
        initial_info["target_position"], dtype=float).tolist()
    initial_qpos = np.asarray(
        env.data.qpos[env._qpos_ids], dtype=float).tolist()

    width = env._objects[target].grip_width
    aim = np.asarray(info["target_position"], dtype=float) + (0.0, 0.0, tuning.grasp_rise)
    offset = solver.calibration.offset_for(width + 2.0 * sp.PAD_CLEARANCE)
    heading = grasp_axis_yaw(env, target)

    with base_aware_ik(env):
        solutions = solver.solve_waypoints(aim, heading, offset, tuning)
    if solutions is None:
        return {"target": target, "outcome": "ik_fail", "success": False}

    # ``solve_waypoints`` tries the jaw yaw and its half-turn equivalent and
    # keeps the first that solves; it does not report which.  Recover it from
    # the grasp pose: wrist_roll tracks -ROLL_OFFSET - psi, so the candidate
    # closest to the solved roll is the one that was used.
    base_yaw = -np.pi / 2.0 - heading
    candidates = (sp._wrap(base_yaw), sp._wrap(base_yaw + np.pi))
    psi = min(candidates,
              key=lambda p: abs(float(solutions["grasp"][4])
                                - sp._wrap(sp._ROLL_OFFSET - p)))
    grasp = solutions["grasp"]
    grasp_tcp = aim - solver.site_rotation(grasp) @ offset
    jaw_open = solver.calibration.angle_for(width + sp.JAW_CLEARANCE)
    jaw_shut = solver.calibration.angle_for(max(width - sp.JAW_SQUEEZE, 0.0))

    # Seed the servo from the grasp solution, exactly like the original
    # `solve_continuous_height`: starting from the randomized arm pose lets
    # the first solve land on the alternate wrist branch, which shows up as
    # 100+ degrees of excess roll and gets the episode rejected.
    q0 = np.asarray(grasp, dtype=float)[:5].copy()
    # The recorder reads `simulation_time_s` from the info paired with each
    # frame, so the first frame needs a populated info dict -- the original
    # `_glide` does exactly this before its loop.
    info: dict = env._info() if on_frame is not None else {}
    # These are *aperture* targets, because `solve_aperture` aims the jaw
    # centre at the point.  Mixing in `grasp_tcp` (a fingertip point) here
    # puts the aperture 25 mm below the object and the grasp closes under it.
    phase_points = {
        "hover": np.array([aim[0], aim[1], tuning.hover_height]),
        "reach": aim + np.array([0.0, 0.0, tuning.approach_height]),
        "descend": aim,
        "close": aim,
        "lift": aim + np.array([0.0, 0.0, tuning.lift_height]),
        "hold": aim + np.array([0.0, 0.0, tuning.lift_height]),
    }

    with base_aware_ik(env):
        plan = _phase_plan(tuning, grasp_tcp)
        # Phase 1 (hover) is a joint-space glide from the current command to
        # the solved hover pose. Starting a Cartesian servo from the grasp
        # solution made the arm dip down to the object and come back up; that
        # artifact must not be imitated by a learned policy.
        start_command = np.asarray(env.data.ctrl[env._actuator_ids], dtype=float)
        hover_target = np.array([*solutions["hover"], jaw_open], dtype=float)
        for index in range(tuning.steps_hover):
            alpha = (index + 1) / tuning.steps_hover
            action = start_command + alpha * (hover_target - start_command)
            action = np.asarray(action, dtype=np.float32)
            if on_frame is not None:
                on_frame(action, env._observation(), info)
            observation, _, _, _, info = env.step(action)

        q0 = np.asarray(solutions["hover"], dtype=float)[:5].copy()
        start = solver.aperture_centre(q0, offset)
        for phase, steps in plan[1:]:
            end = phase_points[phase]
            jaw = jaw_open if phase in ("reach", "descend") else jaw_shut
            for index in range(steps):
                alpha = (index + 1) / steps
                point = start + alpha * (end - start)
                solution = solver.solve_aperture(point, psi, offset, q0)
                if solution is None:
                    solution = q0
                q0 = np.asarray(solution, dtype=float)
                action = np.array([*q0, jaw], dtype=np.float32)
                if on_frame is not None:
                    on_frame(action, env._observation(), info)
                observation, _, _, _, info = env.step(action)
            start = end

    return {
        "target": target,
        "initial_target_position": initial_target_position,
        "initial_qpos": initial_qpos,
        "outcome": "success" if info.get("success") else (
            "dropped" if info.get("grasped") else "missed"),
        "success": bool(info.get("success")),
        "grasped": bool(info.get("grasped")),
        "lift_height": float(info.get("lift_height", 0.0)),
    }
