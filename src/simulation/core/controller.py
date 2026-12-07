import numpy as np

from src.scara_arm import ScaraKinematics


class CartesianVelocityController:
    """Closed-loop proportional Cartesian velocity controller with DLS singularity damping."""

    def __init__(
        self,
        kinematics: ScaraKinematics,
        kp: float = 5.0,
        q_dot_max: np.ndarray | None = None,
        damping: float = 1e-4,
    ):
        """Store kinematics model, proportional gain `kp`, joint limits, and DLS damping."""
        if kp <= 0:
            raise ValueError("kp must be positive.")
        self.kinematics = kinematics
        self.kp = float(kp)
        self.q_dot_max = q_dot_max
        self.damping = float(damping)

    def compute_q_dot(
        self,
        q: np.ndarray,
        target_p: np.ndarray,
        p_dot_ff: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute joint velocities q_dot = J^-1(q) * (kp * (target_p - p) + p_dot_ff)."""
        target_vec = self.kinematics._validate_vec(target_p, "target_p")
        current_p = self.kinematics.get_p(q)
        p_dot_cmd = self.kp * (target_vec - current_p)

        if p_dot_ff is not None:
            p_dot_cmd = p_dot_cmd + self.kinematics._validate_vec(p_dot_ff, "p_dot_ff")

        return self.kinematics.get_q_dot(
            q,
            p_dot_cmd,
            q_dot_max=self.q_dot_max,
            use_pseudo=True,
            damping=self.damping,
        )
