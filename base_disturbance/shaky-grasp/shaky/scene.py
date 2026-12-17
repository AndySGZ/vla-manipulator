"""Tabletop scene with a base that an external mount can move.

The mount is a **mocap** body welded to the arm's base with a stiff equality
constraint.  MuJoCo drives mocap bodies kinematically, so the base follows
``data.mocap_pos`` exactly and the arm's reaction cannot push it back -- which
is the right model of a shaking table or a compliant platform driven by a
motor, and it keeps the disturbance under our control instead of integrating a
free body's drift.

The arm's base also gets a free joint: without it the weld has nothing dynamic
to act on, and the base would stay pinned to the world.
"""

from __future__ import annotations

from pathlib import Path

import mujoco

from mj_env.scene import build_spec

MOUNT = "mount"
BASE_SITE = "base_site"
MOUNT_SITE = "mount_site"

#: Nominal base pose: the same place the fixed-base tabletop scene puts it, so
#: a zero disturbance reproduces the original task exactly.
NOMINAL_POSITION = (0.0, 0.0, 0.0)
#: Stiff weld.  Soft enough to stay well conditioned, stiff enough that the
#: base tracks the mount to well under a millimetre under the arm's load.
WELD_SOLREF = (0.004, 1.0)


def build_model() -> mujoco.MjModel:
    spec = build_spec()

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


def model_paths() -> Path:
    return Path(__file__).resolve().parent
