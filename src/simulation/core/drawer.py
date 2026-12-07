from dataclasses import dataclass
import numpy as np

from .controller import CartesianVelocityController
from .simulator import ScaraSimulator, SimState


@dataclass(frozen=True)
class DrawingMetrics:
    """Quantitative summary of a drawing rollout."""

    completed: bool
    steps: int
    total_time: float
    drawing_time: float
    mean_tracking_error: float
    max_tracking_error: float
    min_manipulability: float
    mean_manipulability: float


def fit_segments_to_workspace(
    segments: list[np.ndarray],
    a1: float,
    a2: float,
    margin: float = 0.85,
    flip_y: bool = True,
) -> list[np.ndarray]:
    """Map image-space segments (Y-down) into the SCARA Cartesian workspace (Y-up)."""
    if not segments:
        return []

    max_r = (a1 + a2) * margin
    half_side = max_r / np.sqrt(2.0)

    all_pts = np.vstack(segments)
    mins = all_pts.min(axis=0)
    maxs = all_pts.max(axis=0)
    span = float(np.max(maxs - mins))

    if span < 1e-12:
        return [np.zeros_like(seg, dtype=float) for seg in segments]

    scale = (2.0 * half_side) / span
    center_orig = 0.5 * (mins + maxs)
    mapped = [(seg - center_orig) * scale for seg in segments]
    if flip_y:
        for seg in mapped:
            seg[:, 1] *= -1.0
    return mapped


class Drawer:
    """Executes multi-stroke segment paths on a ScaraSimulator and logs tracking metrics."""

    def __init__(
        self,
        simulator: ScaraSimulator,
        controller: CartesianVelocityController,
        segments: list[np.ndarray],
        eps: float = 0.02,
        z_draw: float = 0.0,
        z_travel: float = 0.1,
    ):
        """Initialize waypoint state machine over non-empty 2D segments."""
        valid = [np.asarray(seg, dtype=float) for seg in segments if len(seg) >= 1]
        if not valid:
            raise ValueError("Drawer requires at least one non-empty segment.")

        self.simulator = simulator
        self.controller = controller
        self.segments = valid
        self.eps = float(eps)
        self.z_draw = float(z_draw)
        self.z_travel = float(z_travel)

        self.segment_idx = 0
        self.point_idx = 0
        self.is_drawing = False
        self.has_finished = False

        self.steps = 0
        self.total_time = 0.0
        self.drawing_time = 0.0
        self._errors: list[float] = []
        self._manips: list[float] = []

    @property
    def current_target(self) -> np.ndarray | None:
        """Return current 3x1 target [x, y, z]^T or None if finished."""
        if self.has_finished:
            return None
        x, y = self.segments[self.segment_idx][self.point_idx]
        z = self.z_draw if self.is_drawing else self.z_travel
        return np.array([[x], [y], [z]], dtype=float)

    def _advance_target(self) -> None:
        """Advance to the next point or next segment when the current target is reached."""
        if self.has_finished:
            return

        self.point_idx += 1
        if self.point_idx >= len(self.segments[self.segment_idx]):
            self.is_drawing = False
            self.segment_idx += 1
            self.point_idx = 0
            if self.segment_idx >= len(self.segments):
                self.has_finished = True
        else:
            self.is_drawing = True

    def step(self, dt: float = 0.016) -> SimState:
        """Compute control command, step simulator, log metrics, and advance waypoints."""
        state = self.simulator.get_state()
        target = self.current_target
        if target is None:
            return state

        q_dot = self.controller.compute_q_dot(state.q, target)
        state = self.simulator.step(q_dot, dt)

        err = float(np.linalg.norm(target[:2] - state.ee_pos[:2]))
        self.steps += 1
        self.total_time += dt
        if self.is_drawing:
            self.drawing_time += dt
            self._errors.append(err)
        self._manips.append(state.manipulability)

        if err <= self.eps:
            self._advance_target()

        return state

    def run_headless(self, max_steps: int = 20_000, dt: float = 0.016) -> DrawingMetrics:
        """Run the full drawing trajectory without GUI and return quantitative metrics."""
        while not self.has_finished and self.steps < max_steps:
            self.step(dt)
        return self.get_metrics()

    def get_metrics(self) -> DrawingMetrics:
        """Return aggregated tracking error and manipulability metrics."""
        mean_err = float(np.mean(self._errors)) if self._errors else 0.0
        max_err = float(np.max(self._errors)) if self._errors else 0.0
        min_manip = float(np.min(self._manips)) if self._manips else 0.0
        mean_manip = float(np.mean(self._manips)) if self._manips else 0.0
        return DrawingMetrics(
            completed=self.has_finished,
            steps=self.steps,
            total_time=self.total_time,
            drawing_time=self.drawing_time,
            mean_tracking_error=mean_err,
            max_tracking_error=max_err,
            min_manipulability=min_manip,
            mean_manipulability=mean_manip,
        )
