"""Does the expert survive a perturbed base?  Amplitude sweep, both modes.

``offset`` randomises the base once per episode and holds it; ``sway`` moves
it continuously while the arm works.  The expert re-solves its IK every
control step against the live base pose, so both should be survivable -- the
question is how far, and where the cliff is.
"""

from __future__ import annotations

import argparse

from shaky.env import make_env
from shaky.motion import Still, Sway
from shaky.expert import BaseAwareSolver, run_episode

OBJECTS = ("cube_red", "dumbbell_purple")
SEEDS = (0, 1, 2)


def sweep_offset() -> None:
    print("\n=== one fixed offset per episode ===")
    print(f"{'xy mm':>6s} {'tilt deg':>9s} {'yaw deg':>8s} {'object':>16s} {'success':>8s}")
    for xy, tilt, yaw in ((0.0, 0.0, 0.0), (0.010, 2.0, 3.0),
                          (0.020, 4.0, 6.0), (0.040, 8.0, 12.0)):
        for target in OBJECTS:
            env = make_env(motion=Still(xy=xy, tilt_deg=tilt, yaw_deg=yaw))
            solver = BaseAwareSolver(env.model, env)
            hits = 0
            for seed in SEEDS:
                result = run_episode(env, solver, seed=seed, target=target)
                hits += int(result["success"])
            print(f"{xy*1000:6.0f} {tilt:9.1f} {yaw:8.1f} {target:>16s} "
                  f"{hits}/{len(SEEDS)}")
            env.close()


def sweep_sway() -> None:
    print("\n=== continuous sway during the episode (0.5 Hz) ===")
    print(f"{'amp mm':>6s} {'tilt deg':>9s} {'object':>16s} {'success':>8s}")
    for amplitude, tilt in ((0.0, 0.0), (0.005, 1.0), (0.015, 3.0), (0.030, 6.0)):
        for target in OBJECTS:
            env = make_env(motion=Sway(amplitude_mm=amplitude * 1000.0,
                                       hz=0.5, tilt_deg=tilt))
            solver = BaseAwareSolver(env.model, env)
            hits = 0
            for seed in SEEDS:
                result = run_episode(env, solver, seed=seed, target=target)
                hits += int(result["success"])
            print(f"{amplitude*1000:6.0f} {tilt:9.1f} {target:>16s} "
                  f"{hits}/{len(SEEDS)}")
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["offset", "sway", "both"], default="both")
    args = parser.parse_args()
    if args.mode in ("offset", "both"):
        sweep_offset()
    if args.mode in ("sway", "both"):
        sweep_sway()
