import math
import sys
from pathlib import Path
import pygame

from orca_rl.rendering.color_scheme_parser import load_color_schemes
from orca_rl.rendering.drawing_utils import draw_text, draw_arrow, draw_detection_radius, draw_distance_to_goal, Grid
from orca_rl.rendering.interfaces import RendererInterface
from orca_rl.simulator.models.messages import (
    AgentPositionsUpdateMessage,
    RayCastingUpdateMessage,
    SimulationInitializedMessage,
    ObstaclesProcessedMessage,
    GoalsProcessedMessage,
    GoalPositionUpdatedMessage,
    NewObstacleAddedMessage,
    DecorationsProcessedMessage,
    AgentAppearanceMessage
)
from orca_rl.simulator.models.observer import SimulationObserver

COLOR_SCHEMES_FILE = Path(__file__).resolve().parent / 'color_schemes.yaml'


class PyGameRenderer(RendererInterface, SimulationObserver):
    def __init__(self, width, height, color_scheme_file=COLOR_SCHEMES_FILE, color_scheme_name='orca-behaviors',
                 map=None, simulation_steps={}, obstacles=[], goals={}, agents=[], display_caption='ORCA-RL',
                 font_size=8, font_name='arial', cell_size=50, show_goals='all', intelligent_agent_id=0):
        self.color_scheme_config = load_color_schemes(color_scheme_file)
        self.color_scheme = self.color_scheme_config.schemes[color_scheme_name]
        self.show_goals = show_goals
        self.max_ray_length = 18
        self.font_name = font_name
        self.font_size = font_size
        self.map = map
        self.obstacles = obstacles
        self.goals = goals
        self.clock = pygame.time.Clock()
        self.agents = agents
        self.simulation_steps = simulation_steps
        self.cell_size = cell_size
        self.grid = Grid(width, height, cell_size)
        self.raycasting_intersections = None
        self.intelligent_agent_id = intelligent_agent_id

        # Trajectory accumulation (populated per-step by render_step_with_agents)
        self._trajectories: dict = {}

        # Populated by SimulationInitializedMessage; defaults avoid AttributeError
        # if save_trajectory_images is called before the first update().
        self.agent_radii: dict = {}
        self.agent_behaviours: dict = {}
        self.agent_neighbour_dist: dict = {}

        self.window = None
        self.window_width, self.window_height = width, height
        self.display_caption = display_caption
        self._rendering_is_active = False

        self.delay_slider = None
        self.delay = 10

        self.decorations: list = []
        self.inactive_agents: set = set()
        # Drawing-only figures over given agents: {agent_id: "pin" | "guard"}.
        self.agent_markers: dict = {}
        # 'all' labels every agent, 'intelligent' only the intelligent agent, 'none' nobody
        self.label_agents = 'all'
        self.show_grid = True

    def _pygame_event_manager(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._rendering_is_active = False
                break

    def is_active(self):
        return self._rendering_is_active

    def setup(self):
        pygame.init()
        self.window = pygame.display.set_mode(
            (self.window_width, self.window_height))
        pygame.display.set_caption(self.display_caption)
        self._rendering_is_active = True

    def transform_coordinates(self, x, y):
        px = self.window_width / 2 + x * self.cell_size
        py = self.window_height / 2 - y * self.cell_size
        return int(px), int(py)

    def draw_terrain(self, surface=None, over=False):
        """Draw the decoration layer (floors, markings, stair steps, labels).
        Decorations flagged ``over`` are drawn by a second call, after the obstacles."""
        surface = surface or self.window
        for deco in self.decorations:
            if bool(deco.get("over", False)) != over:
                continue
            kind = deco.get("kind")
            color = tuple(deco.get("color", (0, 0, 0)))
            pts = [self.transform_coordinates(x, y) for x, y in deco.get("points", [])]
            if kind == "polygon" and len(pts) >= 3:
                pygame.draw.polygon(surface, color, pts, int(deco.get("width", 0)))
            elif kind == "line" and len(pts) >= 2:
                pygame.draw.lines(surface, color, False, pts, int(deco.get("width", 1)))
            elif kind == "arrow" and len(pts) == 2:
                width = int(deco.get("width", 2))
                pygame.draw.line(surface, color, pts[0], pts[1], width)
                (x0, y0), (x1, y1) = pts
                ang = math.atan2(y1 - y0, x1 - x0)
                head = max(6, int(0.35 * self.cell_size))
                for da in (2.6, -2.6):
                    hx = x1 + head * math.cos(ang + da)
                    hy = y1 + head * math.sin(ang + da)
                    pygame.draw.line(surface, color, (x1, y1), (int(hx), int(hy)), width)
            elif kind == "text" and pts:
                font = pygame.font.Font(pygame.font.match_font(self.font_name),
                                        int(deco.get("size", 12)))
                txt = font.render(str(deco.get("text", "")), True, color)
                rect = txt.get_rect()
                anchor = deco.get("anchor", "c")
                if anchor == "w":
                    rect.midleft = pts[0]
                elif anchor == "e":
                    rect.midright = pts[0]
                else:
                    rect.center = pts[0]
                surface.blit(txt, rect)

    def draw_obstacles(self):
        for obstacle in self.obstacles:
            vertices_transformed = [
                self.transform_coordinates(x, y) for x, y in obstacle]
            pygame.draw.polygon(
                self.window, self.color_scheme.obstacle_color, vertices_transformed, 3)

    def draw_agents(self, step):
        if step in self.simulation_steps:
            for agent_id, x, y in self.simulation_steps[step]:
                x, y = self.transform_coordinates(x, y)
                if agent_id == self.intelligent_agent_id:
                    pygame.draw.circle(
                        self.window, self.color_scheme.obstacle_color, (x, y), 10)
                else:
                    pygame.draw.circle(
                        self.window, self.color_scheme.obstacle_color, (x, y), 10)

    def draw_goals(self):
        if len(self.goals) == 0:
            return
        if self.show_goals == 'none':
            return
        if self.show_goals == 'all':
            for agent_id, goal in self.goals.items():
                x, y = self.transform_coordinates(*goal)
                radius = self.agent_radii.get(agent_id, 10)
                pygame.draw.circle(self.window, self.color_scheme.goal_color, (x, y),
                                int(radius * self.cell_size))
                draw_text(self.window, f"G_{agent_id}", x, y)
        elif self.show_goals == 'intelligent_agent':
            goal = self.goals[self.intelligent_agent_id]
            x,y = self.transform_coordinates(*goal)
            radius = self.agent_radii.get(self.intelligent_agent_id, 10)
            pygame.draw.circle(self.window, self.color_scheme.goal_color, (x, y),
                                int(radius * self.cell_size))
            draw_text(self.window, f"G_{self.intelligent_agent_id}", x, y)

    def draw_intersections(self, agent_x, agent_y):
        if self.raycasting_intersections is None:
            return
        max_ray_length = self.max_ray_length
        for intersection in self.raycasting_intersections:
            if intersection[2] != 0:
                x = agent_x
                y = agent_y
                ray_ang = intersection[0]
                ray_len = intersection[1] * max_ray_length
                ray_x = x + ray_len * math.cos(ray_ang)
                ray_y = y + ray_len * math.sin(ray_ang)
                t_ray_x, t_ray_y = self.transform_coordinates(ray_x, ray_y)
                pygame.draw.circle(self.window, (255, 105, 180), (t_ray_x, t_ray_y), 2)

    def game_loop(self):
        step = 0
        while True:

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

            self.render_step(step)
            step += 1
            self.update_display()

    def render_step(self, step):
        self.window.fill(self.background_color)
        self.grid.draw(window=self.window)
        self.draw_obstacles()
        self.draw_agents(step)
        self.draw_goals()
        draw_text(self.window, f"step: {step}", self.window_width - 10, 10)

    def render_step_with_agents(self, agents, step):
        self._pygame_event_manager()
        if not self._rendering_is_active:
            return
        self.window.fill(self.color_scheme.background_color)
        if self.show_grid:
            self.grid.draw(window=self.window)
        if self.decorations:
            self.draw_terrain()
        self.draw_obstacles()
        if self.decorations:
            self.draw_terrain(over=True)

        for agent_data in agents:
            agent_id = agent_data[0]
            if agent_id in self.inactive_agents:
                # Parked agent: not drawn; its trajectory restarts when it
                # reappears, so the teleport is never drawn as a path.
                self._trajectories.pop(agent_id, None)
                continue
            x, y = agent_data[1], agent_data[2]
            velocity = agent_data[3]
            pref_velocity = agent_data[4]
            distance_to_goal = agent_data[5]
            radius = self.agent_radii.get(agent_id, 10)

            x_screen, y_screen = self.transform_coordinates(x, y)

            if agent_id not in self._trajectories:
                self._trajectories[agent_id] = []
            self._trajectories[agent_id].append((x_screen, y_screen))

            behaviour = self.agent_behaviours.get(agent_id, "default")

            agent_color = self.color_scheme.get_agent_color(behaviour)
            pygame.draw.circle(self.window, agent_color,
                               (x_screen, y_screen), int(radius * self.cell_size))
            if self.decorations:
                ring = 3 if agent_id == self.intelligent_agent_id else 1
                pygame.draw.circle(self.window, (20, 20, 20), (x_screen, y_screen),
                                   int(radius * self.cell_size) + (2 if ring > 1 else 0), ring)

            if self.label_agents == 'all' or (
                    self.label_agents == 'intelligent' and agent_id == self.intelligent_agent_id):
                draw_text(self.window, f"A_{agent_id}", x_screen, y_screen)

        if self.agent_markers:
            self.draw_agent_markers(agents)
        draw_text(self.window, f"Step: {step}", self.window_width - 150, 50)
        self.draw_goals()
        self.draw_intersections(agents[0][1], agents[0][2])
        self.update_display()
        pygame.time.delay(int(self.delay))

    def draw_agent_markers(self, agents):
        """Figures drawn over some agents (visual aid only)."""
        cs = self.cell_size
        for agent_data in agents:
            kind = self.agent_markers.get(agent_data[0])
            if kind is None or agent_data[0] in self.inactive_agents:
                continue
            xs, ys = self.transform_coordinates(agent_data[1], agent_data[2])
            r = self.agent_radii.get(agent_data[0], 0.25) * cs
            if kind == "pin":
                # Lime-green triangle, tip down, floating over the agent.
                tip = (xs, ys - r - 3)
                h, w = 0.75 * cs, 0.6 * cs
                tri = [tip, (xs - w / 2, tip[1] - h), (xs + w / 2, tip[1] - h)]
                pygame.draw.polygon(self.window, (190, 255, 0), tri)
                pygame.draw.polygon(self.window, (30, 50, 0), tri, 2)
            elif kind == "guard":
                self._draw_guard(xs, ys, r)

    def _draw_guard(self, xs, ys, r):
        """Security guard: a navy police-style shield with a gold star over the
        agent, and a "SEGURIDAD" tag above it."""
        navy, gold, white = (20, 34, 90), (250, 200, 30), (255, 255, 255)
        h = max(2.2 * r, 18)                      # shield height, px
        w = 0.82 * h
        top = ys - 0.55 * h
        shield = [(xs - w / 2, top), (xs, top - 0.12 * h), (xs + w / 2, top),
                  (xs + w / 2, top + 0.5 * h), (xs, top + h), (xs - w / 2, top + 0.5 * h)]
        pygame.draw.polygon(self.window, navy, shield)
        pygame.draw.polygon(self.window, gold, shield, 2)
        cx, cy, R = xs, top + 0.42 * h, 0.3 * h
        star = []
        for k in range(10):
            a = -math.pi / 2 + k * math.pi / 5
            rr = R if k % 2 == 0 else 0.45 * R
            star.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
        pygame.draw.polygon(self.window, gold, star)
        font = pygame.font.Font(pygame.font.match_font("arial", bold=True), 11)
        text = font.render("SEGURIDAD", True, white)
        tag = text.get_rect(center=(int(xs), int(top - 0.12 * h - 10)))
        pygame.draw.rect(self.window, navy, tag.inflate(6, 2), border_radius=3)
        self.window.blit(text, tag)

    def update_display(self):
        pygame.display.flip()
        self.clock.tick(60)

    def dispose(self):
        pygame.quit()


    def reset_trajectories(self):
        self._trajectories = {}

    @staticmethod
    def _smooth_trajectory(points, window):
        """Sliding-window average. Returns raw if fewer than *window* points."""
        if len(points) < window:
            return points
        half = window // 2
        smoothed = []
        for i in range(len(points)):
            start = max(0, i - half)
            end = min(len(points), i + half + 1)
            chunk = points[start:end]
            avg_x = int(sum(p[0] for p in chunk) / len(chunk))
            avg_y = int(sum(p[1] for p in chunk) / len(chunk))
            smoothed.append((avg_x, avg_y))
        return smoothed

    def _compute_agent_names(self) -> dict:
        """Map agent_id → filename stem using behaviour groups + intelligent_agent_id."""
        groups: dict = {}
        for aid, beh in self.agent_behaviours.items():
            b = beh or "unknown"
            groups.setdefault(b, []).append(aid)
        for b in groups:
            groups[b].sort()
        sorted_behaviours = sorted(groups.keys(), key=lambda b: groups[b][0])

        names: dict = {}
        for b in sorted_behaviours:
            ids = groups[b]
            single = len(ids) == 1
            for n, aid in enumerate(ids, 1):
                if aid == self.intelligent_agent_id:
                    names[aid] = "intelligent"
                else:
                    names[aid] = b if single else f"{b}_{n}"
        return names

    @staticmethod
    def _draw_labeled_circle(surface, center, radius, fill_color, label, font_size):
        """Filled circle with a 5 px black border and a centered black label."""
        BLACK = (0, 0, 0)
        pygame.draw.circle(surface, fill_color, center, radius)
        pygame.draw.circle(surface, BLACK, center, radius, 5)
        draw_text(surface, label, center[0], center[1],
                  font_size=font_size, font_color=BLACK)

    def save_trajectory_images(self, output_dir, smooth_window=5, gray_alpha=160):
        """Save one PNG per agent: last frame + gray overlay + path + focused agent circle.

        Must be called after at least one render_step_with_agents() call.
        Does not mutate self.window.
        """
        if not self._trajectories:
            return
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        agent_names = self._compute_agent_names()

        marker_radius = self.cell_size // 2
        label_font_size = max(14, self.cell_size // 2)

        for agent_id, trajectory in self._trajectories.items():
            surface_copy = self.window.copy()

            # Semi-transparent gray overlay for desaturation effect
            overlay = pygame.Surface(surface_copy.get_size(), pygame.SRCALPHA)
            overlay.fill((128, 128, 128, gray_alpha))
            surface_copy.blit(overlay, (0, 0))

            # Trajectory path: black border (20 px) then green on top (10 px)
            smoothed = self._smooth_trajectory(trajectory, smooth_window)
            if len(smoothed) >= 2:
                pygame.draw.lines(surface_copy, (0, 0, 0), False, smoothed, 20)
                pygame.draw.lines(surface_copy, (0, 255, 128), False, smoothed, 10)

            # Start marker — white circle with "S"
            if trajectory:
                self._draw_labeled_circle(surface_copy, trajectory[0],
                                          marker_radius, (255, 255, 255),
                                          "S", label_font_size)

            # Goal marker — green circle with "G"
            goal_world = self.goals.get(agent_id)
            if goal_world is not None:
                goal_screen = self.transform_coordinates(*goal_world)
                self._draw_labeled_circle(surface_copy, goal_screen,
                                          marker_radius, (0, 200, 0),
                                          "G", label_font_size)

            if trajectory:
                last_pos = trajectory[-1]
                radius = self.agent_radii.get(agent_id, 10)
                behaviour = self.agent_behaviours.get(agent_id, "default")
                agent_color = self.color_scheme.get_agent_color(behaviour)
                pygame.draw.circle(surface_copy, agent_color, last_pos,
                                   int(radius * self.cell_size))
                draw_text(surface_copy, f"A_{agent_id}", last_pos[0], last_pos[1])

            name = agent_names.get(agent_id, f"agent_{agent_id}")
            pygame.image.save(surface_copy, str(output_dir / f"{name}.png"))

    def update(self, message):
        """
        Method that will be called when the `subject` notifies its observers.
        """
        if isinstance(message, SimulationInitializedMessage):
            print("Simulation initialized.")
            self.agent_radii = {agent_data["agent_id"]: agent_data["radius"]
                                for agent_data in message.agent_initialization_data}
            self.agent_neighbour_dist = {agent_data["agent_id"]: agent_data["neighbor_dist"]
                                         for agent_data in message.agent_initialization_data}
            self.agent_behaviours = {
                agent_data["agent_id"]: agent_data["behaviour"]
                for agent_data in message.agent_initialization_data
            }
        elif isinstance(message, AgentPositionsUpdateMessage):
            self.render_step_with_agents(message.agent_positions, message.step)
        elif isinstance(message, ObstaclesProcessedMessage):
            self.obstacles_processed(message.obstacles)
        elif isinstance(message, GoalsProcessedMessage):
            self.goals_processed(message.goals)
        elif isinstance(message, GoalPositionUpdatedMessage):
            self.goal_position_updated(message.goal_id, message.new_position)
        elif isinstance(message, NewObstacleAddedMessage):
            self.new_obstacle_added(message.obstacle)
        elif isinstance(message, RayCastingUpdateMessage):
            self.raycasting_updated(message.intersections)
        elif isinstance(message, DecorationsProcessedMessage):
            self.decorations = list(message.decorations)
        elif isinstance(message, AgentAppearanceMessage):
            self.inactive_agents = set(message.inactive)
            if message.behaviours:
                self.agent_behaviours.update(message.behaviours)
            if message.radii:
                self.agent_radii.update(message.radii)

    def raycasting_updated(self, intersections):
        self.raycasting_intersections = intersections

    def obstacles_processed(self, obstacles: list):
        self.obstacles = obstacles

    def goals_processed(self, goals: dict):
        self.goals = goals

    def goal_position_updated(self, goal_id: int, new_position: tuple):
        if goal_id in self.goals:
            self.goals[goal_id] = new_position

    def new_obstacle_added(self, obstacle: list):
        self.obstacles.append(obstacle)
