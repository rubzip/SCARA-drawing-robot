import numpy as np


class ImageProcessor:
    """Extracts 2D edge point clouds from grayscale images using Gaussian blur + Canny."""

    def __init__(
        self,
        threshold_1: float = 20.0,
        threshold_2: float = 50.0,
        blur_ksize: int = 5,
    ):
        """Store Canny hysteresis thresholds and odd Gaussian blur kernel size."""
        if blur_ksize > 1 and blur_ksize % 2 == 0:
            raise ValueError("blur_ksize must be an odd positive integer.")
        self.threshold_1 = float(threshold_1)
        self.threshold_2 = float(threshold_2)
        self.blur_ksize = int(blur_ksize)

    def extract_edges(self, img: np.ndarray) -> np.ndarray:
        """Detect edges in a 2D grayscale image and return (N, 2) (x, y) float coordinates.

        1. Applies Gaussian smoothing (if blur_ksize > 1) to suppress pixel noise.
        2. Runs Canny edge detection with (threshold_1, threshold_2).
        3. Converts active edge pixels from (row, col) to (x, y) coordinates.
        """
        import cv2

        if img.ndim != 2:
            raise ValueError(f"Expected 2D grayscale image, got shape {img.shape}.")

        processed = (
            cv2.GaussianBlur(img, (self.blur_ksize, self.blur_ksize), 0)
            if self.blur_ksize > 1
            else img
        )
        edges = cv2.Canny(processed, self.threshold_1, self.threshold_2)
        ys, xs = np.where(edges > 0)
        if len(xs) == 0:
            return np.empty((0, 2), dtype=float)
        return np.column_stack((xs, ys)).astype(float)