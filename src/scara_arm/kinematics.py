import numpy as np


class ScaraKinematics:
    """SCARA 3-DOF Kinematics: Rz(q1) * Tx(a1) * Rz(q2) * Tx(a2) * Tz(q3)."""

    def __init__(self, a1: float, a2: float):
        if a1 <= 0 or a2 <= 0:
            raise ValueError("Link lengths a1 and a2 must be positive.")
        self.a1 = float(a1)
        self.a2 = float(a2)

    @staticmethod
    def _validate_vec(vec: np.ndarray, name: str) -> np.ndarray:
        """Validates a 3-element vector of shape (3,) or (3, 1) and returns shape (3, 1)."""
        arr = np.asarray(vec, dtype=float)
        if arr.shape not in ((3,), (3, 1)):
            raise ValueError(f"{name} must have shape (3,) or (3, 1), got {arr.shape}.")
        return arr.reshape(3, 1)

    def get_j(self, q: np.ndarray) -> np.ndarray:
        """Returns the 3x3 Jacobian matrix at joint configuration q."""
        q_vec = self._validate_vec(q, "q")
        q1, q2, _ = q_vec.ravel()

        s1 = np.sin(q1)
        c1 = np.cos(q1)
        s12 = np.sin(q1 + q2)
        c12 = np.cos(q1 + q2)

        return np.array(
            [
                [-self.a1 * s1 - self.a2 * s12, -self.a2 * s12, 0.0],
                [self.a1 * c1 + self.a2 * c12, self.a2 * c12, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    def get_j_inv(
        self,
        q: np.ndarray,
        use_pseudo: bool = True,
        damping: float = 1e-4,
    ) -> np.ndarray:
        """Returns the 3x3 inverse (or damped/pseudo-inverse) Jacobian matrix at q."""
        j = self.get_j(q)
        # det(J) = a1 * a2 * sin(q2); scale threshold by a1 * a2 for unit invariance
        if abs(np.linalg.det(j)) < 1e-6 * self.a1 * self.a2:
            if not use_pseudo:
                raise np.linalg.LinAlgError("Jacobian is singular or near-singular.")
            if damping > 0.0:
                return j.T @ np.linalg.inv(j @ j.T + (damping ** 2) * np.eye(3))
            return np.linalg.pinv(j)
        return np.linalg.inv(j)

    def get_p(self, q: np.ndarray) -> np.ndarray:
        """Returns the 3x1 end-effector position [x, y, z]^T."""
        q_vec = self._validate_vec(q, "q")
        q1, q2, q3 = q_vec.ravel()

        x = self.a1 * np.cos(q1) + self.a2 * np.cos(q1 + q2)
        y = self.a1 * np.sin(q1) + self.a2 * np.sin(q1 + q2)
        return np.array([[x], [y], [q3]], dtype=float)

    def get_p_dot(self, q: np.ndarray, q_dot: np.ndarray) -> np.ndarray:
        """Returns the 3x1 end-effector velocity given q and q_dot."""
        q_dot_vec = self._validate_vec(q_dot, "q_dot")
        return self.get_j(q) @ q_dot_vec

    def get_q_dot(
        self,
        q: np.ndarray,
        p_dot: np.ndarray,
        q_dot_max: np.ndarray | None = None,
        use_pseudo: bool = True,
        damping: float = 1e-4,
    ) -> np.ndarray:
        """Computes joint velocities q_dot for a desired end-effector velocity p_dot."""
        p_dot_vec = self._validate_vec(p_dot, "p_dot")
        q_dot = self.get_j_inv(q, use_pseudo=use_pseudo, damping=damping) @ p_dot_vec

        if q_dot_max is not None:
            limits = self._validate_vec(q_dot_max, "q_dot_max")
            if np.any(limits <= 0):
                raise ValueError("q_dot_max elements must be strictly positive.")
            scale = float(np.max(np.abs(q_dot) / limits))
            if scale > 1.0:
                q_dot = q_dot / scale

        return q_dot

    def inverse_kinematics(self, p: np.ndarray, elbow_up: bool = False) -> np.ndarray:
        """Analytical inverse kinematics returning joint configuration [q1, q2, q3]^T."""
        p_vec = self._validate_vec(p, "p")
        x, y, z = p_vec.ravel()

        r2 = x ** 2 + y ** 2
        r = np.sqrt(r2)
        r_min = abs(self.a1 - self.a2)
        r_max = self.a1 + self.a2

        if r < r_min - 1e-9 or r > r_max + 1e-9:
            raise ValueError(
                f"Target ({x:.4f}, {y:.4f}) at radius {r:.4f} is outside workspace [{r_min:.4f}, {r_max:.4f}]."
            )

        cos_q2 = np.clip((r2 - self.a1 ** 2 - self.a2 ** 2) / (2.0 * self.a1 * self.a2), -1.0, 1.0)
        sin_q2 = np.sqrt(max(0.0, 1.0 - cos_q2 ** 2))
        if elbow_up:
            sin_q2 = -sin_q2

        q2 = np.arctan2(sin_q2, cos_q2)
        q1 = np.arctan2(y, x) - np.arctan2(self.a2 * sin_q2, self.a1 + self.a2 * cos_q2)
        return np.array([[q1], [q2], [z]], dtype=float)

    def get_link_positions(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns 3x1 positions of (base, elbow, end_effector) for visualization/collision."""
        q_vec = self._validate_vec(q, "q")
        q1, q2, q3 = q_vec.ravel()

        p0 = np.zeros((3, 1), dtype=float)
        p1 = np.array([[self.a1 * np.cos(q1)], [self.a1 * np.sin(q1)], [0.0]], dtype=float)
        p2 = self.get_p(q_vec)
        return p0, p1, p2

    def get_manipulability(self, q: np.ndarray) -> float:
        """Returns Yoshikawa's manipulability index sqrt(det(J @ J^T))."""
        j = self.get_j(q)
        return float(np.sqrt(max(0.0, np.linalg.det(j @ j.T))))
