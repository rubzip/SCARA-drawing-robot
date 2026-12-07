import matplotlib.pyplot as plt
import numpy as np


def plot_points(
    points: np.ndarray,
    figsize: tuple[int, int] = (8, 8),
    title: str | None = None,
) -> plt.Figure:
    """Render an (N, 2) edge point cloud with an inverted Y-axis matching image coordinates."""
    fig, ax = plt.subplots(figsize=figsize)
    if len(points) > 0:
        ax.scatter(points[:, 0], points[:, 1], s=1)
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    if title:
        ax.set_title(title)
    return fig


def plot_segments(
    segments: list[np.ndarray],
    figsize: tuple[int, int] = (8, 8),
    title: str | None = None,
    show_travel: bool = False,
) -> plt.Figure:
    """Render ordered drawing strokes and optional dashed pen-up travel transitions."""
    fig, ax = plt.subplots(figsize=figsize)
    for i, seg in enumerate(segments):
        ax.plot(seg[:, 0], seg[:, 1], linewidth=1.5)
        if show_travel and i > 0:
            prev_end = segments[i - 1][-1]
            curr_start = seg[0]
            ax.plot(
                [prev_end[0], curr_start[0]],
                [prev_end[1], curr_start[1]],
                linestyle="--",
                color="gray",
                alpha=0.5,
                linewidth=0.8,
            )
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    if title:
        ax.set_title(title)
    return fig
