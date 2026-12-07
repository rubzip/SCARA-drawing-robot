import argparse
from pathlib import Path
import numpy as np

from src.segment_extractor.core.io import load_segments_json
from src.simulation.core import (
    CartesianVelocityController,
    Drawer,
    ScaraSimulator,
    fit_segments_to_workspace,
)
from src.simulation.ui import run_drawing_demo


def main() -> None:
    """Run SCARA drawing simulation in headless or Pygame mode."""
    parser = argparse.ArgumentParser(description="SCARA 3-DOF drawing simulation")
    parser.add_argument(
        "file",
        nargs="?",
        default="data/smile.json",
        help="Path to segments JSON file (default: data/smile.json)",
    )
    parser.add_argument("--headless", action="store_true", help="Run without Pygame GUI")
    parser.add_argument("--a1", type=float, default=1.0, help="Link 1 length")
    parser.add_argument("--a2", type=float, default=1.0, help="Link 2 length")
    parser.add_argument("--kp", type=float, default=6.0, help="Cartesian proportional gain")
    args = parser.parse_args()

    json_path = Path(args.file)
    segments = (
        load_segments_json(json_path)
        if json_path.exists()
        else [np.array([[-0.5, 0.0], [0.0, 0.8], [0.5, 0.0]])]
    )
    fitted = fit_segments_to_workspace(segments, args.a1, args.a2)

    sim = ScaraSimulator(a1=args.a1, a2=args.a2)
    ctrl = CartesianVelocityController(sim.kinematics, kp=args.kp, q_dot_max=sim.q_dot_max)
    drawer = Drawer(sim, ctrl, fitted, eps=0.02)

    if args.headless:
        metrics = drawer.run_headless()
        print(metrics)
    else:
        metrics = run_drawing_demo(drawer)
        print(metrics)


if __name__ == "__main__":
    main()
