from dataclasses import dataclass
import numpy as np
from scipy.spatial import KDTree


@dataclass(frozen=True)
class PathResult:
    """Stores intermediate and final segment lists produced by PathGenerator."""

    raw_segments: list[np.ndarray]
    simplified_segments: list[np.ndarray]
    sorted_segments: list[np.ndarray]


class PathGenerator:
    """Converts an unordered 2D edge point cloud into simplified, ordered drawing strokes."""

    def __init__(
        self,
        distance_threshold: float = 5.0,
        rdp_eps: float = 2.0,
        min_length: float = 0.0,
        normalize: bool = True,
        target_range: tuple[float, float] = (0.0, 1.0),
        allow_reverse: bool = True,
    ):
        """Initialize chaining, RDP simplification, normalization, and TSP sorting parameters."""
        if distance_threshold <= 0:
            raise ValueError("distance_threshold must be positive.")
        if rdp_eps < 0:
            raise ValueError("rdp_eps must be non-negative.")

        self.distance_threshold = float(distance_threshold)
        self.rdp_eps = float(rdp_eps)
        self.min_length = float(min_length)
        self.normalize = bool(normalize)
        self.target_range = target_range
        self.allow_reverse = bool(allow_reverse)

    def points_to_segments(self, points: np.ndarray) -> list[np.ndarray]:
        """Chain an (N, 2) point cloud into ordered polylines using KDTree proximity.

        Starting from each unvisited point as a seed, grows a chain from both ends by
        repeatedly picking the nearest unvisited neighbor within `distance_threshold`.
        """
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"points must have shape (N, 2), got {pts.shape}.")
        if len(pts) == 0:
            return []

        n = len(pts)
        visited = np.zeros(n, dtype=bool)
        tree = KDTree(pts)
        segments: list[np.ndarray] = []

        for seed in range(n):
            if visited[seed]:
                continue

            visited[seed] = True
            chain = [seed]

            for _ in range(2):
                chain.reverse()
                while True:
                    tail = chain[-1]
                    neighbors = tree.query_ball_point(pts[tail], self.distance_threshold)
                    unvisited = [idx for idx in neighbors if not visited[idx]]
                    if not unvisited:
                        break

                    dists = np.linalg.norm(pts[unvisited] - pts[tail], axis=1)
                    next_idx = unvisited[int(np.argmin(dists))]
                    visited[next_idx] = True
                    chain.append(next_idx)

            segments.append(pts[chain])

        return segments

    @staticmethod
    def _point_to_line_distances(
        points: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
    ) -> np.ndarray:
        """Compute perpendicular distances from points (M, 2) to the line [start, end]."""
        line_vec = end - start
        line_len = float(np.linalg.norm(line_vec))
        if line_len < 1e-12:
            return np.linalg.norm(points - start, axis=1)

        rel = points - start
        cross = np.abs(line_vec[0] * rel[:, 1] - line_vec[1] * rel[:, 0])
        return cross / line_len

    def _rdp_recursive(self, points: np.ndarray) -> np.ndarray:
        """Recursively apply Ramer-Douglas-Peucker to keep points deviating > rdp_eps."""
        if len(points) <= 2:
            return points

        dists = self._point_to_line_distances(points[1:-1], points[0], points[-1])
        max_idx = int(np.argmax(dists)) + 1
        max_dist = float(dists[max_idx - 1])

        if max_dist > self.rdp_eps:
            left = self._rdp_recursive(points[: max_idx + 1])
            right = self._rdp_recursive(points[max_idx:])
            return np.vstack((left[:-1], right))

        return np.vstack((points[0], points[-1]))

    def simplify_segment(self, segment: np.ndarray) -> np.ndarray | None:
        """Simplify a single (K, 2) polyline with RDP and drop degenerate/short strokes."""
        pts = np.asarray(segment, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"segment must have shape (K, 2), got {pts.shape}.")
        if len(pts) < 2:
            return None

        simplified = self._rdp_recursive(pts)
        if len(simplified) == 2:
            chord = float(np.linalg.norm(simplified[-1] - simplified[0]))
            if chord < max(self.rdp_eps, self.min_length):
                return None

        if self.min_length > 0.0:
            arc_len = float(np.sum(np.linalg.norm(np.diff(simplified, axis=0), axis=1)))
            if arc_len < self.min_length:
                return None

        return simplified

    def simplify_segments(self, segments: list[np.ndarray]) -> list[np.ndarray]:
        """Apply `simplify_segment` to all segments and filter out dropped ones."""
        result: list[np.ndarray] = []
        for seg in segments:
            simplified = self.simplify_segment(seg)
            if simplified is not None and len(simplified) >= 2:
                result.append(simplified)
        return result

    def normalize_segments(self, segments: list[np.ndarray]) -> list[np.ndarray]:
        """Scale and shift all segments into `target_range` while preserving aspect ratio."""
        if not segments:
            return []

        all_pts = np.vstack(segments)
        mins = all_pts.min(axis=0)
        maxs = all_pts.max(axis=0)
        span = float(np.max(maxs - mins))

        low, high = self.target_range
        if span < 1e-12:
            center = np.full(2, 0.5 * (low + high), dtype=float)
            return [np.tile(center, (len(seg), 1)) for seg in segments]

        scale = (high - low) / span
        return [(seg - mins) * scale + low for seg in segments]

    def sort_segments(
        self,
        segments: list[np.ndarray],
        start: int = 0,
    ) -> list[np.ndarray]:
        """Order segments via greedy nearest-neighbor TSP to minimize pen-up travel distance.

        When `allow_reverse` is True, each next stroke can be traversed forward or reversed
        depending on which endpoint is closer to the current pen position.
        """
        n = len(segments)
        if n <= 1:
            return [seg.copy() for seg in segments]
        if not (0 <= start < n):
            raise ValueError(f"start index {start} out of bounds for {n} segments.")

        starts = np.array([seg[0] for seg in segments], dtype=float)
        ends = np.array([seg[-1] for seg in segments], dtype=float)
        visited = np.zeros(n, dtype=bool)
        visited[start] = True

        ordered = [segments[start].copy()]
        curr_pos = ends[start]

        for _ in range(n - 1):
            d_start = np.where(visited, np.inf, np.linalg.norm(starts - curr_pos, axis=1))
            best_start_idx = int(np.argmin(d_start))

            if self.allow_reverse:
                d_end = np.where(visited, np.inf, np.linalg.norm(ends - curr_pos, axis=1))
                best_end_idx = int(np.argmin(d_end))
                if d_end[best_end_idx] < d_start[best_start_idx]:
                    idx = best_end_idx
                    seg = segments[idx][::-1].copy()
                else:
                    idx = best_start_idx
                    seg = segments[idx].copy()
            else:
                idx = best_start_idx
                seg = segments[idx].copy()

            visited[idx] = True
            ordered.append(seg)
            curr_pos = seg[-1]

        return ordered

    def generate(self, points: np.ndarray) -> PathResult:
        """Run the full path pipeline: chain points -> simplify -> normalize -> TSP sort."""
        raw = self.points_to_segments(points)
        simplified = self.simplify_segments(raw)
        if self.normalize:
            simplified = self.normalize_segments(simplified)
        sorted_segs = self.sort_segments(simplified)

        return PathResult(
            raw_segments=raw,
            simplified_segments=simplified,
            sorted_segments=sorted_segs,
        )
