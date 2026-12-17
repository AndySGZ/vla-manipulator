"""Desk scene variant whose arm base can be moved by a mocap mount.

Same mechanism as ``shaky.scene`` (mocap body + stiff weld) but built on the
desk_place MJCF, so the pick-and-place task can be exposed to the full
disturbance library without changing the task itself.
"""

from __future__ import annotations

from pathlib import Path

import mujoco

from mj_env.scene import build_spec

SCENE_XML = Path(__file__).resolve().parents[1] / "desk_place" / "scene.xml"

MOUNT = "mount"
BASE_SITE = "base_site"
MOUNT_SITE = "mount_site"
NOMINAL_POSITION = (0.0, 0.0, 0.0)
WELD_SOLREF = (0.004, 1.0)


def build_model() -> mujoco.MjModel:
    spec = build_spec(SCENE_XML)
    base = spec.body("base")
    base.add_freejoint(name="base_free")
    base.add_site(name=BASE_SITE, size=[0.001, 0.001, 0.001])

    mount = spec.worldbody.add_body(name=MOUNT, mocap=1)
    mount.pos = list(NOMINAL_POSITION)
    mount.add_site(name=MOUNT_SITE, size=[0.001, 0.001, 0.001])

    weld = spec.add_equality()
    weld.name = "mount_weld"
    weld.type = mujoco.mjtEq.mjEQ_WELD
    weld.name1 = MOUNT_SITE
    weld.name2 = BASE_SITE
    weld.objtype = mujoco.mjtObj.mjOBJ_SITE
    weld.solref = list(WELD_SOLREF)
    weld.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    return spec.compile()
