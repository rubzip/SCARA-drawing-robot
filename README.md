# SCARA-Drawing application
End-to-end robotics software to turn any 2D image into executable drawing trajectories for a 3-DOF SCARA arm.
The pipeline combines computer vision edge extraction, TSP-based path optimization, analytical/differential kinematics, and simulation.

## Config
Dependencies and virtual environments are managed with `uv` (`pyproject.toml` + `uv.lock`). Sync the environment and run the unit test suite (`tests/`):
```bash
uv sync
uv run pytest -v
```

## Segment extraction
For making a robot to draw, first of all we need to know what to draw. A simple version would be just make the robot to draw straight lines or circles, but that would be to simple.

For making the robot draw almos anything first we implemented a software for extracting the main points from a drawing, then grouping them in semgents, sorting them for making them more efficent.


### Edge extraction
First, the input image is smoothed with a Gaussian blur to suppress high-frequency noise, then Canny edge detection (`cv2.Canny`) extracts the main contour pixels. The active edge pixels are converted into an $(N, 2)$ array of $(x, y)$ coordinates in `ImageProcessor.extract_edges`.

### Segment grouping
Unordered edge pixels are grouped into continuous strokes using a `scipy.spatial.KDTree` in `PathGenerator.points_to_segments`. Starting from each unvisited seed, the chain grows from both ends by greedily picking the nearest unvisited neighbor within `distance_threshold`.

### Simplification
Raw pixel chains contain redundant points, so we apply the Ramer-Douglas-Peucker (RDP) algorithm (`PathGenerator.simplify_segment`) to keep only vertices deviating more than $\varepsilon$ from the chord. Afterwards, strokes are optionally normalized to $[0, 1]$ while preserving aspect ratio.

### Sorting & Salesman problem
To minimize pen-up air travel between strokes, ordering is treated as a Traveling Salesman Problem solved with a greedy nearest-neighbor heuristic (`PathGenerator.sort_segments`). Each next stroke can also be reversed (`allow_reverse=True`) if its endpoint is closer than its start:

```math
d_{\text{next}} = \min\!\left(\|p_{\text{curr}} - s_j\|_2,\; \|p_{\text{curr}} - e_j\|_2\right)
```

### GUI
It could be done just using a script, but I considered that having a simple GUI would make more efficent the iteration process until finetuning the parameters in edge extraction. It was done with `Streamlit`. Upload an image (e.g., `imgs/smile.jpg`), tune the thresholds, and download `segments.json`:

```bash
uv run streamlit run src/segment_extractor/main.py
```

| Input Image | Segment Extractor UI | Extracted Segments |
| :---: | :---: | :---: |
| ![Input Image](imgs/smile.jpg) | ![Segment Extractor UI](imgs/examples/segment_extractor.png) | ![Extracted Segments](imgs/examples/segments.png) |

## Modelling
We model a 3-DOF RRT SCARA arm with kinematic chain $R_z(q_1) T_x(a_1) R_z(q_2) T_x(a_2) T_z(q_3)$ in `ScaraKinematics`, with forward kinematics $p(q)$ and Jacobian $J(q) = \partial p / \partial q$:

```math
p(q) = \begin{bmatrix} a_1\cos(q_1) + a_2\cos(q_1 + q_2) \\ a_1\sin(q_1) + a_2\sin(q_1 + q_2) \\ q_3 \end{bmatrix}, \quad
J(q) = \begin{bmatrix} -a_1\sin(q_1) - a_2\sin(q_1+q_2) & -a_2\sin(q_1+q_2) & 0 \\ a_1\cos(q_1) + a_2\cos(q_1+q_2) & a_2\cos(q_1+q_2) & 0 \\ 0 & 0 & 1 \end{bmatrix}
```

Near kinematic singularities, where $|\det(J)| = a_1 a_2 |\sin(q_2)| \approx 0$, `get_j_inv` switches from `inv(J)` to Damped Least Squares $J^T(J J^T + \lambda^2 I)^{-1}$ to prevent exploding joint velocities.

## Simulation
`ScaraSimulator` exposes a headless `reset` / `step` loop decoupled from rendering, paired with `CartesianVelocityController` and `Drawer` to log tracking error and manipulability metrics. Run either the Pygame demo or headless benchmark on `data/smile.json`:

```bash
uv run python -m src.simulation.main data/smile.json
uv run python -m src.simulation.main data/smile.json --headless
```

| Step 1 | Step 2 | Step 3 |
| :---: | :---: | :---: |
| ![SCARA Drawing Step 1](imgs/examples/scara-1.png) | ![SCARA Drawing Step 2](imgs/examples/scara-2.png) | ![SCARA Drawing Step 3](imgs/examples/scara-3.png) |




