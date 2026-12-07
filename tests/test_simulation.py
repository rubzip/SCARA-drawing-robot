from pathlib import Path
import unittest
import numpy as np

from src.segment_extractor.core.io import load_segments_json
from src.simulation import (
    CartesianVelocityController,
    Drawer,
    ScaraSimulator,
    fit_segments_to_workspace,
)


class TestScaraSimulator(unittest.TestCase):
    def test_reset_and_step_saturation(self) -> None:
        sim = ScaraSimulator(a1=1.0, a2=1.0, q_dot_max=np.array([2.0, 2.0, 1.0]))
        s0 = sim.reset()
        self.assertGreater(s0.manipulability, 0.5)  # Non-singular default pose

        s1 = sim.step(np.array([10.0, -10.0, 5.0]), dt=0.1)
        # Joint deltas must respect q_dot_max * dt = [0.2, -0.2, 0.1]
        np.testing.assert_allclose(s1.q - s0.q, [[0.2], [-0.2], [0.1]], atol=1e-12)

        with self.assertRaises(ValueError):
            sim.step(np.zeros(3), dt=0.0)


class TestControllerAndDrawer(unittest.TestCase):
    def test_controller_converges_to_target(self) -> None:
        sim = ScaraSimulator(a1=1.0, a2=1.0)
        ctrl = CartesianVelocityController(sim.kinematics, kp=6.0, q_dot_max=sim.q_dot_max)
        target = np.array([[0.8], [0.8], [0.0]])

        for _ in range(150):
            q_dot = ctrl.compute_q_dot(sim.q, target)
            state = sim.step(q_dot, dt=0.016)

        err = float(np.linalg.norm(state.ee_pos - target))
        self.assertLess(err, 1e-2)

    def test_headless_drawer_completes_synthetic_and_smile(self) -> None:
        sim = ScaraSimulator(a1=1.0, a2=1.0)
        ctrl = CartesianVelocityController(sim.kinematics, kp=8.0, q_dot_max=sim.q_dot_max)

        segs = [
            np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5]]),
            np.array([[-0.3, 0.3], [0.3, 0.3]]),
        ]
        fitted = fit_segments_to_workspace(segs, 1.0, 1.0)
        drawer = Drawer(sim, ctrl, fitted, eps=0.03)
        metrics = drawer.run_headless(max_steps=5000, dt=0.016)

        self.assertTrue(metrics.completed)
        self.assertGreater(metrics.drawing_time, 0.0)
        self.assertGreater(metrics.min_manipulability, 0.0)

        smile_path = Path("data/smile.json")
        if smile_path.exists():
            sim.reset()
            smile_segs = fit_segments_to_workspace(load_segments_json(smile_path), 1.0, 1.0)
            smile_drawer = Drawer(sim, ctrl, smile_segs, eps=0.03)
            smile_metrics = smile_drawer.run_headless(max_steps=15_000, dt=0.016)
            self.assertTrue(smile_metrics.completed)


if __name__ == "__main__":
    unittest.main()
