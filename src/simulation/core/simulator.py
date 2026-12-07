from dataclasses import dataclass
import numpy as np

from src.scara_arm import ScaraKinematics


@dataclass(frozen=True)
class SimState:
    """Snapshot of the SCARA arm state after a simulation step."""

    q: np.ndarray
    p: np.ndarray
    elbow_pos: np.ndarray
    ee_pos: np.ndarray
    manipulability: float


class ScaraSimulator:
    """Headless 3-DOF SCARA kinematic simulator with a Gym-like reset/step API."""

    def __init__(
        self,
        a1: float = 1.0,
        a2: float = 1.0,
        q_init: np.ndarray | None = None,
        q_dot_max: np.ndarray | None = None,
    ):
        """Initialize kinematics, velocity limits, and a non-singular default pose."""
        self.kinematics = ScaraKinematics(a1, a2)
        self.default_q = (
            np.array([[0.0], [np.pi / 2], [0.0]], dtype=float)
            if q_init is None
            else self.kinematics._validate_vec(q_init, "q_init").copy()
        )
        self.q_dot_max = (
            np.array([[3.0], [3.0], [1.0]], dtype=float)
            if q_dot_max is None
            else self.kinematics._validate_vec(q_dot_max, "q_dot_max").copy()
        )
        if np.any(self.q_dot_max <= 0):
            raise ValueError("q_dot_max elements must be strictly positive.")

        self.q = self.default_q.copy()

    def reset(self, q: np.ndarray | None = None) -> SimState:
        """Reset joint configuration to `q` (or `default_q`) and return the initial state."""
        self.q = (
            self.default_q.copy()
            if q is None
            else self.kinematics._validate_vec(q, "q").copy()
        )
        return self.get_state()

    def step(self, q_dot: np.ndarray, dt: float) -> SimState:
        """Advance the simulation by `dt` seconds under saturated joint velocity `q_dot`."""
        if dt <= 0:
            raise ValueError("dt must be positive.")

        cmd = self.kinematics._validate_vec(q_dot, "q_dot")
        q_dot_eff = np.clip(cmd, -self.q_dot_max, self.q_dot_max)

        self.q = self.q + q_dot_eff * float(dt)
        # Wrap revolute joints q1, q2 to [-pi, pi) while leaving prismatic z unwrapped
        self.q[0, 0] = (self.q[0, 0] + np.pi) % (2.0 * np.pi) - np.pi
        self.q[1, 0] = (self.q[1, 0] + np.pi) % (2.0 * np.pi) - np.pi
        return self.get_state()

    def get_state(self) -> SimState:
        """Compute and return current joint, Cartesian, link, and manipulability state."""
        _, elbow, ee = self.kinematics.get_link_positions(self.q)
        return SimState(
            q=self.q.copy(),
            p=ee.copy(),
            elbow_pos=elbow.copy(),
            ee_pos=ee.copy(),
            manipulability=self.kinematics.get_manipulability(self.q),
        )
