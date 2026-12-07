import numpy as np

from src.simulation.core import Drawer, DrawingMetrics, SimState


BG = (25, 25, 25)
WHITE = (240, 240, 240)
BLUE = (60, 140, 255)
RED = (255, 70, 70)
BTN_COLOR = (90, 90, 220)


class App:
    """Pygame interactive viewer for the SCARA drawing simulation."""

    def __init__(
        self,
        drawer: Drawer,
        width: int = 900,
        height: int = 700,
        px_per_unit: float = 160.0,
    ):
        """Store simulation drawer, window geometry, and runtime UI state."""
        self.drawer = drawer
        self.width = width
        self.height = height
        self.px_per_unit = px_per_unit
        self.center = (width // 2, height // 2)

        self.speed_mult = 1.0
        self.paused = False
        self.running = True
        self.trace_segments: list[list[tuple[int, int]]] = []
        self.current_trace: list[tuple[int, int]] = []

        self._pygame = None
        self.screen = None
        self.clock = None
        self.font = None
        self.button_rect = None

    def to_screen(self, xy: np.ndarray) -> tuple[int, int]:
        """Convert Cartesian (x, y) robot coordinates to Pygame screen pixels (Y-down)."""
        x, y = float(xy[0]), float(xy[1])
        return (
            int(self.center[0] + x * self.px_per_unit),
            int(self.center[1] - y * self.px_per_unit),
        )

    def handle_events(self) -> None:
        """Process window quit, SPACE pause/resume, and 2x speed button clicks."""
        pg = self._pygame
        for event in pg.event.get():
            if event.type == pg.QUIT:
                self.running = False
            elif event.type == pg.KEYDOWN and event.key == pg.K_SPACE:
                self.paused = not self.paused
            elif (
                event.type == pg.MOUSEBUTTONDOWN
                and self.button_rect is not None
                and self.button_rect.collidepoint(event.pos)
            ):
                self.speed_mult = min(16.0, self.speed_mult * 2.0)

    def update(self, dt: float) -> SimState:
        """Advance the drawer if active and record pen-down trace points."""
        if not self.paused and not self.drawer.has_finished:
            state = self.drawer.step(dt * self.speed_mult)
        else:
            state = self.drawer.simulator.get_state()

        if self.drawer.is_drawing:
            self.current_trace.append(self.to_screen(state.ee_pos[:2, 0]))
        elif self.current_trace:
            self.trace_segments.append(self.current_trace)
            self.current_trace = []

        return state

    def plot_traces(self) -> None:
        """Draw completed and in-progress pen-down strokes."""
        pg = self._pygame
        for seg in self.trace_segments:
            if len(seg) > 1:
                pg.draw.lines(self.screen, BLUE, False, seg, 3)
        if len(self.current_trace) > 1:
            pg.draw.lines(self.screen, BLUE, False, self.current_trace, 3)

    def plot_arm(self, state: SimState) -> None:
        """Draw the 2-link SCARA arm, joints, and active target marker."""
        if self.drawer.has_finished:
            return

        pg = self._pygame
        elbow_px = self.to_screen(state.elbow_pos[:2, 0])
        ee_px = self.to_screen(state.ee_pos[:2, 0])

        pg.draw.line(self.screen, WHITE, self.center, elbow_px, 5)
        pg.draw.line(self.screen, WHITE, elbow_px, ee_px, 5)
        pg.draw.circle(self.screen, WHITE, self.center, 8)
        pg.draw.circle(self.screen, WHITE, elbow_px, 6)
        pg.draw.circle(self.screen, WHITE, ee_px, 6)

        target = self.drawer.current_target
        if target is not None:
            pg.draw.circle(self.screen, RED, self.to_screen(target[:2, 0]), 6)

    def plot_hud(self, state: SimState) -> None:
        """Render simulation status, time/manipulability metrics, and speed button."""
        pg = self._pygame
        status = (
            "FINISHED"
            if self.drawer.has_finished
            else ("PAUSED" if self.paused else ("DRAWING" if self.drawer.is_drawing else "MOVING"))
        )
        self.screen.blit(
            self.font.render(f"State: {status} ({self.speed_mult:.0f}x)", True, WHITE),
            (15, 15),
        )
        self.screen.blit(
            self.font.render(
                f"Time: {self.drawer.total_time:.2f}s | Manip: {state.manipulability:.3f}",
                True,
                WHITE,
            ),
            (15, 45),
        )
        self.screen.blit(self.font.render("SPACE = Pause/Resume", True, WHITE), (15, 75))

        pg.draw.rect(self.screen, BTN_COLOR, self.button_rect)
        self.screen.blit(self.font.render("Faster (2x)", True, WHITE), (23, 122))

    def run(self) -> DrawingMetrics:
        """Initialize Pygame, run the main render/step loop, and return DrawingMetrics."""
        import pygame

        self._pygame = pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("SCARA Drawing Simulation")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 24)
        self.button_rect = pygame.Rect(15, 115, 110, 30)

        while self.running:
            dt = self.clock.tick(60) / 1000.0
            self.handle_events()
            state = self.update(dt)

            self.screen.fill(BG)
            self.plot_traces()
            self.plot_arm(state)
            self.plot_hud(state)
            pygame.display.flip()

        pygame.quit()
        return self.drawer.get_metrics()


def run_drawing_demo(
    drawer: Drawer,
    width: int = 900,
    height: int = 700,
    px_per_unit: float = 160.0,
) -> DrawingMetrics:
    """Convenience wrapper that runs the Pygame App for a given Drawer."""
    return App(drawer, width=width, height=height, px_per_unit=px_per_unit).run()
