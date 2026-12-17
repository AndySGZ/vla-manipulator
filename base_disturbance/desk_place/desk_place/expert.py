"""Scripted pick-and-place expert for the desk scene.

Same machinery as the pick expert -- calibration offset, aperture-centred IK,
psi folding -- plus a carry/lower/release tail.  The base is fixed here, so the
IK runs in the world frame exactly as the original ``scripted_pick`` does.
"""

from __future__ import annotations

import numpy as np

from mj_env.scripts import scripted_pick as sp
from mj_env.scripts.scripted_pick import (
    GraspSolver,
    PickTuning,
    grasp_axis_yaw,
    randomize_initial_arm,
    solve_top_down,
)

from .env import MAT_CENTRE
from .base_aware import BaseAwareSolver, base_aware_ik

#: TCP height for the carry and for the release, above the table.
CARRY_HEIGHT = 0.14
LOWER_HEIGHT = 0.045


def _glide(env, target, steps, on_frame=None, info=None):
    start = np.asarray(env.data.ctrl[env._actuator_ids], dtype=float)
    target = np.asarray(target, dtype=float)
    observation = env._observation() if on_frame is not None else None
    if info is None:
        info = env._info()
    for index in range(steps):
        alpha = (index + 1) / steps
        action = start + alpha * (target - start)
        if on_frame is not None:
            on_frame(np.asarray(action, dtype=np.float32).copy(), observation, info)
        observation, _, _, _, info = env.step(action)
    return info


def run_episode(env, solver: GraspSolver, *, seed: int, target: str = "cube_red",
                tuning: PickTuning | None = None, on_frame=None,
                cube_xy=None) -> dict:
    tuning = tuning or PickTuning()
    _, info = env.reset(seed=seed, options={"target_object": target})
    cube_position = env.place_cube() if cube_xy is None else env.place_cube(cube_xy)
    randomize_initial_arm(env, seed)

    width = env._objects[target].grip_width
    aim = np.asarray(cube_position, dtype=float) + (0.0, 0.0, tuning.grasp_rise)
    offset = solver.calibration.offset_for(width + 2.0 * sp.PAD_CLEARANCE)
    heading = grasp_axis_yaw(env, target)
    solutions = solver.solve_waypoints(aim, heading, offset, tuning)
    if solutions is None:
        return {"outcome": "ik_fail", "success": False}

    jaw_open = solver.calibration.angle_for(width + sp.JAW_CLEARANCE)
    jaw_shut = solver.calibration.angle_for(max(width - sp.JAW_SQUEEZE, 0.0))
    psi = float(solutions["psi"]) if "psi" in solutions else -np.pi / 2.0 - heading

    info = _glide(env, np.array([*solutions["hover"], jaw_open]),
                  tuning.steps_hover, on_frame)
    info = _glide(env, np.array([*solutions["reach"], jaw_open]),
                  tuning.steps_reach, on_frame, info)
    info = _glide(env, np.array([*solutions["grasp"], jaw_open]),
                  tuning.steps_descend, on_frame, info)
    info = _glide(env, np.array([*solutions["grasp"], jaw_shut]),
                  tuning.steps_close, on_frame, info)
    info = _glide(env, np.array([*solutions["lift"], jaw_shut]),
                  tuning.steps_lift, on_frame, info)
    grabbed = bool(info.get("grasped"))

    carry = np.array([MAT_CENTRE[0], MAT_CENTRE[1], CARRY_HEIGHT])
    lower = np.array([MAT_CENTRE[0], MAT_CENTRE[1], LOWER_HEIGHT])
    q_above = solve_top_down(solver.arm, carry, psi, solutions["lift"])
    q_low = solve_top_down(solver.arm, lower, psi,
                           q_above if q_above is not None else solutions["lift"])
    if q_above is None or q_low is None:
        return {"outcome": "ik_fail", "success": False, "grasped": grabbed}

    info = _glide(env, np.array([*q_above, jaw_shut]), 30, on_frame, info)
    info = _glide(env, np.array([*q_low, jaw_shut]), 25, on_frame, info)
    info = _glide(env, np.array([*q_low, jaw_open]), 15, on_frame, info)
    info = _glide(env, np.array([*q_above, jaw_open]), 20, on_frame, info)
    for _ in range(10):
        info = _glide(env, np.array([*q_above, jaw_open]), 1, on_frame, info)

    placed = env.cube_on_mat()
    return {
        "outcome": "success" if placed and grabbed else ("missed" if not grabbed else "place_fail"),
        "success": bool(placed and grabbed),
        "grasped": grabbed,
        "cube_position": np.asarray(env.data.xpos[env._cube_id], dtype=float).tolist(),
    }


def run_episode_dynamic(env, solver: BaseAwareSolver, *, seed: int,
                        target: str = "cube_red",
                        tuning: PickTuning | None = None,
                        on_frame=None, cube_xy=None) -> dict:
    """Pick-and-place with the IK re-solved against the live base pose.

    Used for the disturbed-base variants: the base-aware IK turns the script
    into a servo so a moving base does not drag the gripper off the object or
    off the mat.
    """
    tuning = tuning or PickTuning()
    _, info = env.reset(seed=seed, options={"target_object": target})
    cube_position = env.place_cube() if cube_xy is None else env.place_cube(cube_xy)
    randomize_initial_arm(env, seed)

    width = env._objects[target].grip_width
    aim = np.asarray(cube_position, dtype=float) + (0.0, 0.0, tuning.grasp_rise)
    offset = solver.calibration.offset_for(width + 2.0 * sp.PAD_CLEARANCE)
    heading = grasp_axis_yaw(env, target)
    with base_aware_ik(env):
        solutions = solver.solve_waypoints(aim, heading, offset, tuning)
    if solutions is None:
        return {"outcome": "ik_fail", "success": False}

    jaw_open = solver.calibration.angle_for(width + sp.JAW_CLEARANCE)
    jaw_shut = solver.calibration.angle_for(max(width - sp.JAW_SQUEEZE, 0.0))
    base_yaw = -np.pi / 2.0 - heading
    candidates = (sp._wrap(base_yaw), sp._wrap(base_yaw + np.pi))
    psi = min(candidates,
              key=lambda p: abs(float(solutions["grasp"][4])
                                - sp._wrap(sp._ROLL_OFFSET - p)))
    grasp = solutions["grasp"]
    q0 = np.asarray(grasp, dtype=float)[:5].copy()
    # APERTURE-space heights for carry/lower, matching the fixed-base expert's
    # TCP-space heights through the same calibration offset.
    rotation_grasp = solver.site_rotation(grasp)
    carry_aperture = np.array([MAT_CENTRE[0], MAT_CENTRE[1], CARRY_HEIGHT]) + rotation_grasp @ offset
    lower_aperture = np.array([MAT_CENTRE[0], MAT_CENTRE[1], LOWER_HEIGHT]) + rotation_grasp @ offset
    phase_points = {
        "hover": np.array([aim[0], aim[1], tuning.hover_height]),
        "reach": aim + np.array([0.0, 0.0, tuning.approach_height]),
        "descend": aim,
        "close": aim,
        "lift": aim + np.array([0.0, 0.0, tuning.lift_height]),
        "carry": carry_aperture,
        "lower": lower_aperture,
        "open": lower_aperture,
        "retreat": carry_aperture,
        "hold": carry_aperture,
    }
    plan = [
        ("hover", tuning.steps_hover), ("reach", tuning.steps_reach),
        ("descend", tuning.steps_descend), ("close", tuning.steps_close),
        ("lift", tuning.steps_lift), ("carry", 30), ("lower", 25),
        ("open", 15), ("retreat", 20), ("hold", 10),
    ]
    info = env._info() if on_frame is not None else {}
    grabbed = False
    with base_aware_ik(env):
        # Hover in joint space from the current command.  Starting the
        # Cartesian servo from the grasp solution made the arm dip to the
        # object first and then climb to hover -- an artifact that a learned
        # policy should not imitate.
        start_command = np.asarray(env.data.ctrl[env._actuator_ids], dtype=float)
        hover_target = np.array([*solutions["hover"], jaw_open], dtype=float)
        for index in range(plan[0][1]):
            alpha = (index + 1) / plan[0][1]
            action = start_command + alpha * (hover_target - start_command)
            action = np.asarray(action, dtype=np.float32)
            if on_frame is not None:
                on_frame(action, env._observation(), info)
            observation, _, _, _, info = env.step(action)
            grabbed = grabbed or bool(info.get("grasped"))

        q0 = np.asarray(solutions["hover"], dtype=float)[:5].copy()
        start = solver.aperture_centre(q0, offset)
        for phase, steps in plan[1:]:
            end = phase_points[phase]
            jaw = jaw_open if phase in ("reach", "descend",
                                         "open", "retreat", "hold") else jaw_shut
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
                grabbed = grabbed or bool(info.get("grasped"))
            start = end

    placed = env.cube_on_mat()
    return {
        "outcome": "success" if placed and grabbed else ("missed" if not grabbed else "place_fail"),
        "success": bool(placed and grabbed),
        "grasped": grabbed,
        "cube_position": np.asarray(env.data.xpos[env._cube_id], dtype=float).tolist(),
    }
