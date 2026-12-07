import unittest
import numpy as np

from src.scara_arm import ScaraKinematics


class TestScaraKinematics(unittest.TestCase):
    def setUp(self) -> None:
        self.kin = ScaraKinematics(1.0, 0.5)

    def test_invalid_link_lengths(self) -> None:
        for a1, a2 in [(0.0, 1.0), (1.0, -0.5), (-1.0, -1.0)]:
            with self.assertRaises(ValueError):
                ScaraKinematics(a1, a2)

    def test_invalid_vector_shapes(self) -> None:
        with self.assertRaises(ValueError):
            self.kin.get_p(np.array([0.0, 0.0]))
        with self.assertRaises(ValueError):
            self.kin.get_j(np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            self.kin.get_p_dot(np.zeros(3), np.zeros(2))

    def test_forward_kinematics_known_poses(self) -> None:
        p0 = self.kin.get_p(np.array([0.0, 0.0, 0.25]))
        self.assertEqual(p0.shape, (3, 1))
        np.testing.assert_allclose(p0, [[1.5], [0.0], [0.25]], atol=1e-12)

        p90 = self.kin.get_p(np.array([np.pi / 2, 0.0, -0.1]))
        np.testing.assert_allclose(p90, [[0.0], [1.5], [-0.1]], atol=1e-12)

        p_elbow = self.kin.get_p(np.array([0.0, np.pi / 2, 0.0]))
        np.testing.assert_allclose(p_elbow, [[1.0], [0.5], [0.0]], atol=1e-12)

    def test_jacobian_matches_finite_differences(self) -> None:
        eps = 1e-7
        for a1, a2 in [(1.0, 0.5), (180.0, 180.0)]:
            kin = ScaraKinematics(a1, a2)
            for q in [np.array([0.4, 0.9, 0.2]), np.array([-1.1, -0.6, 0.0])]:
                j_num = np.zeros((3, 3))
                for i in range(3):
                    dq = np.zeros(3)
                    dq[i] = eps
                    j_num[:, i] = ((kin.get_p(q + dq) - kin.get_p(q - dq)) / (2 * eps)).ravel()
                np.testing.assert_allclose(kin.get_j(q), j_num, atol=1e-5)

    def test_inverse_jacobian_and_singularity_handling(self) -> None:
        q = np.array([0.4, 0.9, 0.2])
        j = self.kin.get_j(q)
        j_inv = self.kin.get_j_inv(q)
        np.testing.assert_allclose(j @ j_inv, np.eye(3), atol=1e-9)

        for q_sing in [np.array([0.3, 0.0, 0.1]), np.array([0.3, np.pi, 0.1])]:
            with self.assertRaises(np.linalg.LinAlgError):
                self.kin.get_j_inv(q_sing, use_pseudo=False)

            j_dls = self.kin.get_j_inv(q_sing, use_pseudo=True, damping=1e-4)
            self.assertEqual(j_dls.shape, (3, 3))
            self.assertTrue(np.all(np.isfinite(j_dls)))

            j_pinv = self.kin.get_j_inv(q_sing, use_pseudo=True, damping=0.0)
            self.assertTrue(np.all(np.isfinite(j_pinv)))

    def test_velocity_kinematics_and_saturation(self) -> None:
        q = np.array([0.4, 0.9, 0.2])
        q_dot = np.array([[0.1], [-0.2], [0.05]])
        p_dot = self.kin.get_p_dot(q, q_dot)
        self.assertEqual(p_dot.shape, (3, 1))
        np.testing.assert_allclose(self.kin.get_q_dot(q, p_dot), q_dot, atol=1e-9)

        q_dot_max = np.array([1.0, 0.5, 0.25])
        q_dot_sat = self.kin.get_q_dot(q, np.array([10.0, -5.0, 2.0]), q_dot_max=q_dot_max)
        self.assertTrue(np.all(np.abs(q_dot_sat.ravel()) <= q_dot_max + 1e-12))

    def test_analytical_inverse_kinematics(self) -> None:
        q = np.array([0.5, 0.8, 0.3])
        p = self.kin.get_p(q)

        for elbow_up in (False, True):
            q_ik = self.kin.inverse_kinematics(p, elbow_up=elbow_up)
            np.testing.assert_allclose(self.kin.get_p(q_ik), p, atol=1e-9)

        with self.assertRaises(ValueError):
            self.kin.inverse_kinematics(np.array([2.0, 0.0, 0.0]))
        with self.assertRaises(ValueError):
            self.kin.inverse_kinematics(np.array([0.1, 0.0, 0.0]))

    def test_link_positions_and_manipulability(self) -> None:
        q = np.array([0.4, 0.9, 0.2])
        p0, p1, p2 = self.kin.get_link_positions(q)
        np.testing.assert_allclose(p0, 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(p1)), self.kin.a1)
        np.testing.assert_allclose(p2, self.kin.get_p(q))

        w = self.kin.get_manipulability(q)
        self.assertAlmostEqual(w, self.kin.a1 * self.kin.a2 * abs(np.sin(q[1])))
        self.assertAlmostEqual(self.kin.get_manipulability(np.array([0.2, 0.0, 0.0])), 0.0)


if __name__ == "__main__":
    unittest.main()
