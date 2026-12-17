"""Disturbance modes for the base, behind one interface.

Every mode answers the same two questions:

``reset(rng)``
    Draw this episode's random bits (direction, phase, static offset).
``pose(t)``
    Where the base should be at simulation time ``t``, as an offset from the
    nominal pose plus an orientation.

The environment owns the mocap mount; a mode only computes numbers, so a new
disturbance never touches the physics.  Modes already implemented:

``still``   one base pose per episode, held
``sway``    sinusoidal back-and-forth
``push``    a short shove every few seconds, springing back
``circle``  uniform circular motion, period adjustable

Add a mode by subclassing :class:`BaseMotion` and registering it in ``MODES``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np


def quat(yaw: float, tilt: float, tilt_axis: np.ndarray) -> np.ndarray:
    yaw_q = np.empty(4)
    mujoco.mju_axisAngle2Quat(yaw_q, np.array([0.0, 0.0, 1.0]), yaw)
    tilt_q = np.empty(4)
    mujoco.mju_axisAngle2Quat(tilt_q, np.asarray(tilt_axis, dtype=float), tilt)
    out = np.empty(4)
    mujoco.mju_mulQuat(out, tilt_q, yaw_q)
    return out


IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


class BaseMotion:
    """Base class: no motion at all unless a subclass says otherwise."""

    name = "none"

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def pose(self, t: float):
        return np.zeros(3), IDENTITY.copy()

    def params(self) -> dict:
        return {}

    def describe(self) -> str:
        return self.name


@dataclass
class Still(BaseMotion):
    """One base pose per episode, sampled uniformly inside the envelope."""

    name = "still"
    xy: float = 0.0
    z: float = 0.0
    tilt_deg: float = 0.0
    yaw_deg: float = 0.0
    _position: np.ndarray = field(default_factory=lambda: np.zeros(3), init=False)
    _quaternion: np.ndarray = field(default_factory=lambda: IDENTITY.copy(), init=False)

    def reset(self, rng: np.random.Generator) -> None:
        self._position = np.array([
            rng.uniform(-self.xy, self.xy),
            rng.uniform(-self.xy, self.xy),
            rng.uniform(-self.z, self.z),
        ])
        yaw = math.radians(rng.uniform(-self.yaw_deg, self.yaw_deg))
        angle = math.radians(rng.uniform(0.0, self.tilt_deg))
        axis = np.array([math.cos(rng.uniform(0, 2 * math.pi)),
                         math.sin(rng.uniform(0, 2 * math.pi)), 0.0])
        self._quaternion = quat(yaw, angle, axis)

    def pose(self, t: float):
        return self._position.copy(), self._quaternion.copy()

    def params(self) -> dict:
        return {"xy_mm": self.xy * 1000, "z_mm": self.z * 1000,
                "tilt_deg": self.tilt_deg, "yaw_deg": self.yaw_deg}


@dataclass
class Sway(BaseMotion):
    """Sinusoidal sway; the base oscillates about the nominal pose."""

    name = "sway"
    amplitude_mm: float = 0.0
    hz: float = 0.5
    tilt_deg: float = 0.0
    _phase: float = field(default=0.0, init=False)

    def reset(self, rng: np.random.Generator) -> None:
        self._phase = float(rng.uniform(0.0, 2 * math.pi))

    def pose(self, t: float):
        amplitude = self.amplitude_mm / 1000.0
        phase = 2 * math.pi * self.hz * t + self._phase
        position = np.array([
            amplitude * math.sin(phase),
            amplitude * math.sin(2 * phase + 1.1),
            0.0,
        ])
        tilt = math.radians(self.tilt_deg) * math.sin(phase * 1.3)
        return position, quat(0.0, tilt, np.array([1.0, 0.0, 0.0]))

    def params(self) -> dict:
        return {"amplitude_mm": self.amplitude_mm, "hz": self.hz,
                "tilt_deg": self.tilt_deg}


@dataclass
class Heave(BaseMotion):
    """Vertical oscillation: the base rides up and down, nothing else moves.

    This is the one disturbance that changes how far the table is from the
    shoulder, so it stresses reach rather than lateral tracking.  Peak vertical
    acceleration is ``(2*pi*f)^2 * A``; 15 mm at 0.5 Hz is 0.15 m/s^2, well
    below gravity, and grows with the square of the frequency.
    """

    name = "heave"
    amplitude_mm: float = 15.0
    hz: float = 0.5
    _phase: float = field(default=0.0, init=False)

    def reset(self, rng: np.random.Generator) -> None:
        self._phase = float(rng.uniform(0.0, 2 * math.pi))

    def peak_acceleration(self) -> float:
        return (2 * math.pi * self.hz) ** 2 * self.amplitude_mm / 1000.0

    def pose(self, t: float):
        amplitude = self.amplitude_mm / 1000.0
        z = amplitude * math.sin(2 * math.pi * self.hz * t + self._phase)
        return np.array([0.0, 0.0, z]), IDENTITY.copy()

    def params(self) -> dict:
        return {"amplitude_mm": self.amplitude_mm, "hz": self.hz,
                "peak_accel_m_s2": round(self.peak_acceleration(), 3)}


@dataclass
class Push(BaseMotion):
    """A hand shove: a half-sine displacement that springs back, every period.

    A hand does not move a bench smoothly -- it hits it, the mount sways out,
    and a compliant mount brings it back.  A half-sine has that shape and,
    because both ends have zero velocity, it never yanks the wrist.
    """

    name = "push"
    mm: float = 0.0
    tilt_deg: float = 0.0
    period_s: float = 2.5
    duration_s: float = 0.25
    _angle: float = field(default=0.0, init=False)
    _delay: float = field(default=0.0, init=False)

    def reset(self, rng: np.random.Generator) -> None:
        self._angle = float(rng.uniform(0.0, 2 * math.pi))
        self._delay = float(rng.uniform(0.9, 1.6))

    def _envelope(self, t: float) -> float:
        if self.mm <= 0.0:
            return 0.0
        since = (t - self._delay) % max(self.period_s, 1e-6)
        if since >= self.duration_s:
            return 0.0
        return math.sin(math.pi * since / max(self.duration_s, 1e-6))

    def pose(self, t: float):
        envelope = self._envelope(t)
        if envelope == 0.0:
            return np.zeros(3), IDENTITY.copy()
        amplitude = self.mm / 1000.0 * envelope
        direction = np.array([math.cos(self._angle), math.sin(self._angle), 0.0])
        axis = np.array([-math.sin(self._angle), math.cos(self._angle), 0.0])
        return direction * amplitude, quat(0.0, math.radians(self.tilt_deg) * envelope, axis)

    def params(self) -> dict:
        return {"mm": self.mm, "tilt_deg": self.tilt_deg,
                "period_s": self.period_s, "duration_s": self.duration_s}


@dataclass
class Circle(BaseMotion):
    """Uniform circular motion: constant speed around a circle of ``radius``.

    ``period_s`` sets the angular rate, so the speed is ``2*pi*radius/period``.
    The base keeps a fixed heading unless ``yaw_follow`` is set, in which case
    it turns with the tangent, like a vehicle driving the circle.
    """

    name = "circle"
    radius_mm: float = 20.0
    period_s: float = 4.0
    tilt_deg: float = 0.0
    yaw_follow: bool = False
    _phase: float = field(default=0.0, init=False)
    _direction: int = field(default=1, init=False)

    def reset(self, rng: np.random.Generator) -> None:
        self._phase = float(rng.uniform(0.0, 2 * math.pi))
        self._direction = 1 if rng.uniform() < 0.5 else -1

    def _angle(self, t: float) -> float:
        rate = 2 * math.pi / max(self.period_s, 1e-6)
        return self._direction * rate * t + self._phase

    def pose(self, t: float):
        angle = self._angle(t)
        radius = self.radius_mm / 1000.0
        position = np.array([radius * math.cos(angle),
                             radius * math.sin(angle), 0.0])
        if self.yaw_follow:
            # Heading along the tangent: angle + 90 degrees, in the travel
            # direction.
            yaw = angle + self._direction * math.pi / 2.0
        else:
            yaw = 0.0
        tilt = math.radians(self.tilt_deg)
        return position, quat(yaw, tilt, np.array([1.0, 0.0, 0.0]))

    def speed(self) -> float:
        """Circular speed in mm/s, for sanity checks and logs."""
        return 2 * math.pi * self.radius_mm / max(self.period_s, 1e-6)

    def params(self) -> dict:
        return {"radius_mm": self.radius_mm, "period_s": self.period_s,
                "tilt_deg": self.tilt_deg, "yaw_follow": self.yaw_follow,
                "speed_mm_s": round(self.speed(), 2)}


MODES: dict[str, type[BaseMotion]] = {
    "none": BaseMotion,
    "still": Still,
    "sway": Sway,
    "heave": Heave,
    "push": Push,
    "circle": Circle,
}


def from_spec(name: str, **kwargs) -> BaseMotion:
    """Build a mode by name, ignoring keys the mode does not define."""
    mode_class = MODES.get(name)
    if mode_class is None:
        raise ValueError(f"unknown disturbance mode {name!r}; "
                         f"expected one of {sorted(MODES)}")
    if mode_class is BaseMotion:
        return BaseMotion()
    allowed = {f for f in mode_class.__dataclass_fields__}
    unknown = set(kwargs) - allowed
    if unknown:
        raise ValueError(f"{name} does not take {sorted(unknown)}")
    return mode_class(**kwargs)
