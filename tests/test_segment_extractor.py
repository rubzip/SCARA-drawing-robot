import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None


@unittest.skipUnless(HAS_SCIPY, "scipy is required for PathGenerator tests")
class TestPathGenerator(unittest.TestCase):
    def setUp(self) -> None:
        from src.segment_extractor.core.path_generator import PathGenerator

        self.PathGenerator = PathGenerator

    def test_points_to_segments_chaining(self) -> None:
        gen = self.PathGenerator(distance_threshold=2.0)
        self.assertEqual(gen.points_to_segments(np.empty((0, 2))), [])

        line1 = np.column_stack([np.linspace(0, 10, 11), np.zeros(11)])
        line2 = np.column_stack([np.linspace(50, 60, 11), np.full(11, 50.0)])
        segs = gen.points_to_segments(np.vstack([line1, line2]))
        self.assertEqual(len(segs), 2)

    def test_simplify_segment_and_closed_loop(self) -> None:
        gen = self.PathGenerator(rdp_eps=0.5)
        straight = np.column_stack([np.linspace(0, 10, 20), np.zeros(20)])
        simp = gen.simplify_segment(straight)
        self.assertIsNotNone(simp)
        self.assertEqual(len(simp), 2)

        # Closed loop where start == end must not divide by zero
        closed = np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 0.0], [0.0, 0.0]])
        simp_closed = gen.simplify_segment(closed)
        self.assertIsNotNone(simp_closed)
        self.assertGreaterEqual(len(simp_closed), 3)

        # Single point / short segment dropped
        self.assertIsNone(gen.simplify_segment(np.array([[1.0, 1.0]])))
        self.assertIsNone(gen.simplify_segment(np.array([[0.0, 0.0], [0.1, 0.1]])))

    def test_normalize_segments_and_zero_span(self) -> None:
        gen = self.PathGenerator(target_range=(0.0, 1.0))
        normed = gen.normalize_segments([np.array([[0.0, 0.0], [10.0, 5.0]])])
        np.testing.assert_allclose(normed[0], [[0.0, 0.0], [1.0, 0.5]])

        degen = gen.normalize_segments([np.array([[3.0, 3.0], [3.0, 3.0]])])
        np.testing.assert_allclose(degen[0], 0.5)

    def test_sort_segments_with_and_without_reversal(self) -> None:
        s0 = np.array([[0.0, 0.0], [10.0, 0.0]])
        s1 = np.array([[20.0, 0.0], [11.0, 0.0]])

        gen_rev = self.PathGenerator(allow_reverse=True)
        ordered_rev = gen_rev.sort_segments([s0, s1], start=0)
        np.testing.assert_allclose(ordered_rev[1][0], [11.0, 0.0])

        gen_no_rev = self.PathGenerator(allow_reverse=False)
        ordered_no_rev = gen_no_rev.sort_segments([s0, s1], start=0)
        np.testing.assert_allclose(ordered_no_rev[1][0], [20.0, 0.0])

        with self.assertRaises(ValueError):
            gen_rev.sort_segments([s0, s1], start=5)

    def test_generate_pipeline(self) -> None:
        gen = self.PathGenerator(distance_threshold=2.0, rdp_eps=0.5, normalize=True)
        line1 = np.column_stack([np.linspace(0, 10, 11), np.zeros(11)])
        line2 = np.column_stack([np.linspace(20, 12, 9), np.full(9, 10.0)])
        res = gen.generate(np.vstack([line1, line2]))

        self.assertEqual(len(res.raw_segments), 2)
        self.assertEqual(len(res.sorted_segments), 2)
        all_pts = np.vstack(res.sorted_segments)
        self.assertGreaterEqual(float(all_pts.min()), 0.0)
        self.assertLessEqual(float(all_pts.max()), 1.0)


@unittest.skipUnless(HAS_SCIPY, "scipy is required by segment_extractor.core")
class TestSegmentIO(unittest.TestCase):
    def test_json_roundtrip(self) -> None:
        from src.segment_extractor.core.io import (
            load_segments_json,
            save_segments_json,
            segments_to_json,
        )

        segs = [np.array([[0.0, 1.0], [2.0, 3.0]]), np.array([[4.0, 5.0], [6.0, 7.0]])]
        js = segments_to_json(segs)
        self.assertIsInstance(js, str)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "nested" / "segs.json"
            save_segments_json(segs, out_path)
            loaded = load_segments_json(out_path)
            self.assertEqual(len(loaded), len(segs))
            for orig, rec in zip(segs, loaded):
                np.testing.assert_allclose(orig, rec)


@unittest.skipUnless(HAS_CV2 and HAS_SCIPY, "opencv-python and scipy are required for ImageProcessor tests")
class TestImageProcessor(unittest.TestCase):
    def test_extract_edges_on_synthetic_rectangle(self) -> None:
        from src.segment_extractor.core.image_processor import ImageProcessor
        from src.segment_extractor.core.io import load_grayscale_image

        img = np.zeros((100, 100), dtype=np.uint8)
        img[25:75, 25:75] = 255
        gray = load_grayscale_image(img)
        self.assertEqual(gray.shape, (100, 100))

        proc = ImageProcessor(threshold_1=20, threshold_2=50, blur_ksize=3)
        pts = proc.extract_edges(gray)
        self.assertEqual(pts.ndim, 2)
        self.assertEqual(pts.shape[1], 2)
        self.assertGreater(len(pts), 50)


if __name__ == "__main__":
    unittest.main()
