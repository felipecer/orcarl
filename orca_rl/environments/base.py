import gymnasium as gym
import yaml
import numpy as np
from gymnasium import spaces, logger
from orca_rl.simulator.engines.ORCARLEngine import ORCARLEngine
from orca_rl.simulator.engines.base import SimulationState
from orca_rl.simulator.models.messages import AgentPositionsUpdateMessage, GoalsProcessedMessage, ObstaclesProcessedMessage, RayCastingUpdateMessage, SimulationInitializedMessage
from orca_rl.simulator.models.observer import SimulationSubject
from orca_rl.simulator.models.simulation import Simulation as SimulationModel
from orca_rl.rendering.pygame_renderer import PyGameRenderer
from orca_rl.rendering.text_renderer import TextRenderer
from rvo2_rl.rl import ObsMode


class RVOBaseEnv2(gym.Env, SimulationSubject):
    """
    Base environment for MIAC single-agent scenarios.
    Centralizes:
      - Config loading
      - Seeding
      - Rendering
      - Consistent signatures (step, reset, render, etc.)
      - Default 'naive' / 'min_dist' step behavior
    """

    metadata = {'render.modes': ['ansi', 'rgb_array', 'human']}

    def __init__(self, config_file=None, render_mode="human", seed=None, step_mode='min_dist', use_lidar=False, use_obs_mask=True, mode=ObsMode.Cartesian):
        """
        :param config_file: path to YAML config (optional)
        :param render_mode: 'human', 'rgb_array', 'ansi', or None
        :param seed: optional random seed
        :param step_mode: 'naive' or 'min_dist'; defines how step interprets the action
        """
        gym.Env().__init__()
        SimulationSubject.__init__(self)
        self.config_file = config_file
        self.render_mode = render_mode
        self.seed_val = seed
        self.step_mode = step_mode
        self.engine = None
        self.use_lidar = use_lidar

        if config_file:
            self._load_config(config_file)

        self.max_step_count = self.world_config.max_steps
        self.intelligent_agent_id = self.world_config.intelligent_agent_id
        if hasattr(self, 'world_config'):
            self._init_simulator(use_lidar=use_lidar,
                                 use_obs_mask=use_obs_mask, mode=mode)

        self.action_space = spaces.Box(
            low=np.array([-np.pi, -2.0], dtype=np.float32),
            high=np.array([np.pi, 2.0], dtype=np.float32),
            dtype=np.float32
        )
        agent_bounds = self.engine.get_obs_limits()
        self.observation_space = spaces.Box(
            low=agent_bounds["low"],
            high=agent_bounds["high"]
        )

    def _load_config(self, config_file):
        """Load YAML configuration and store it in self.world_config."""
        with open(config_file, 'r') as stream:
            config_data = yaml.safe_load(stream)
        self.world_config = SimulationModel(**config_data['simulation'])

    def _init_simulator(self, use_lidar=False, use_obs_mask=False, mode=ObsMode.Cartesian):
        """Initialize the RVO2 simulator and register dynamics."""
        self.engine = ORCARLEngine(max_steps=self.max_step_count, world_config=self.world_config,
                                   simulation_id="test_simulation", seed=self.seed_val)

        for dynamic_config in self.world_config.dynamics:
            self.engine.register_dynamic(dynamic_config)

        self._init_renderers()

        self.engine.initialize_simulation(
            use_lidar=use_lidar, use_obs_mask=use_obs_mask, mode=mode)

        if self.render_mode != None:
            self.notify_observers(SimulationInitializedMessage(
                step=-1, agent_initialization_data=self.engine.agent_initialization_data))
            self.notify_observers(GoalsProcessedMessage(
                step=-1, goals=self.engine.agent_goals))
            self.notify_observers(ObstaclesProcessedMessage(
                step=-1, obstacles=self.engine.obstacle_shapes))

    def _init_renderers(self):
        """
        Registers the renderer for self.render_mode.
        - 'human'      -> Normal PyGameRenderer with a visible window.
        - 'rgb_array'  -> RecordablePyGameRenderer for silent capturing.
        - 'ansi'       -> TextRenderer in console.
        - None         -> No rendering at all.
        """
        if self.render_mode is None:
            self.renderer = None
            return

        wcfg = self.engine.world_config.map_settings
        window_width = int((wcfg.x_max - wcfg.x_min) * wcfg.cell_size)
        window_height = int((wcfg.y_max - wcfg.y_min) * wcfg.cell_size)
        show_goals = wcfg.show_goals
        if self.render_mode == "human":
            self.renderer = PyGameRenderer(
                width=window_width,
                height=window_height,
                cell_size=int(wcfg.cell_size),
                obstacles=[],
                goals={},
                show_goals=show_goals,
                intelligent_agent_id=self.intelligent_agent_id
            )
            self.renderer.setup()
            self.register_observer(self.renderer)

        elif self.render_mode == "rgb_array":
            from orca_rl.rendering.recordable_pygame_renderer import RecordablePyGameRenderer

            self.renderer = RecordablePyGameRenderer(
                width=window_width,
                height=window_height,
                cell_size=int(wcfg.cell_size),
                obstacles=[],
                goals={},
                record_all=False
            )
            self.renderer.setup()
            self.register_observer(self.renderer)

        elif self.render_mode == "ansi":
            self.renderer = TextRenderer()
            self.renderer.setup()
            self.register_observer(self.renderer)

        else:
            self.renderer = None

    def step(self, action):
        if self.engine is None:
            raise RuntimeError(
                "Simulator not initialized. Please check your config_file.")

        self.engine.set_pref_vel_all_agents()
        if self.step_mode == 'min_dist':
            pref_vel_ag_0 = self.engine.get_agent_pref_velocity(
                self.intelligent_agent_id)
            base_vel = np.array([pref_vel_ag_0.x(), pref_vel_ag_0.y()])
        elif self.step_mode == 'naive':
            base_vel = np.zeros(2, dtype=np.float32)
        else:
            raise ValueError("Unknown step_mode: {}".format(self.step_mode))

        delta_angle, delta_mag = action
        base_theta = np.arctan2(base_vel[1], base_vel[0])
        angle = base_theta + delta_angle
        dev_vector = delta_mag * \
            np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
        new_vel = base_vel + dev_vector

        min_magnitude = self.engine.get_agent_min_speed(
            self.intelligent_agent_id)
        max_magnitude = self.engine.get_agent_max_speed(
            self.intelligent_agent_id)
        magnitude = np.linalg.norm(new_vel)

        if magnitude < min_magnitude:
            if magnitude > 1e-9:
                clipped = (new_vel / magnitude) * min_magnitude
            else:
                clipped = np.zeros_like(new_vel)
        elif magnitude > max_magnitude:
            clipped = (new_vel / magnitude) * max_magnitude
        else:
            clipped = new_vel
        self.engine.store_pref_vel_man_update(
            self.intelligent_agent_id, tuple(clipped))

        self.engine.execute_simulation_step()
        self._after_engine_step()
        self.engine.current_step += 1
        obs = self._get_obs()

        done = self.is_done(self.intelligent_agent_id)

        truncated = (self.engine.get_state() == SimulationState.STOPPED)
        reward = self.calculate_reward(
            self.intelligent_agent_id, done, truncated)

        info = self._get_info()
        return obs, reward, done, truncated, info

    def _after_engine_step(self):
        """Hook for subclasses: runs right after the RVO2 step, before the observation."""

    def render(self):
        """
        Draws the current state. Returns the frame in 'rgb_array' mode, None otherwise.
        """
        if self.renderer is None:
            logger.warn("Render called but no renderer is initialized.")
            return None

        if self.render_mode == "human":
            agent_data = self.engine.collect_agents_batch_data()
            step = self.engine.get_step_count()
            if self.use_lidar:
                lidar_readings = self.engine.get_lidar_readings(
                    self.intelligent_agent_id)
                self.notify_observers(RayCastingUpdateMessage(
                    step=step, intersections=lidar_readings))
            self.notify_observers(AgentPositionsUpdateMessage(
                step=step, agent_positions=agent_data))

            return None

        elif self.render_mode == "rgb_array":
            agent_data = self.engine.collect_agents_batch_data()
            step = self.engine.get_step_count()
            if self.use_lidar:
                lidar_readings = self.engine.get_lidar_readings(
                    self.intelligent_agent_id)
                self.notify_observers(RayCastingUpdateMessage(
                    step=step, intersections=lidar_readings))
            self.notify_observers(AgentPositionsUpdateMessage(
                step=step, agent_positions=agent_data))
            return self.renderer.get_rgb_array()

        elif self.render_mode == "ansi":
            return None

        return None

    def reset(self, seed=None, options=None):
        """Resets the environment and the simulation."""
        if self.engine is None:
            raise RuntimeError(
                "Simulator is not initialized. Make sure config_file is valid.")

        self.engine.reset()
        return self._get_obs(), self._get_info()

    def calculate_reward(self, agent_id, done, truncated):
        """Reward function normalized across environments (ms = max_steps).

        Per-step penalty: -1.0
        Winning bonus:    +2 * ms  (applied once on goal reached)
        Speed bonus:      +2 * ms * (fraction_saved)^1.5
        Truncation:       ms * (1 - dist_to_goal) - (ms - step_count)
        """
        step_count = self.engine.get_step_count()
        max_steps = self.max_step_count

        reward = -1.0

        if done:
            steps_saved = max(max_steps - step_count, 0)
            fraction_saved = steps_saved / max_steps  # ∈ [0, 1]
            # Keeps the return of a successful episode positive
            winning_bonus = float(max_steps * 2)
            speed_bonus = float(max_steps*2) * (fraction_saved ** 1.5)
            reward += winning_bonus + speed_bonus
            return reward

        if truncated and not done:
            dist_to_goal = self.engine.get_distance_to_goal(agent_id, True)
            proximity_bonus = float(max_steps) * (1.0 - dist_to_goal)
            remaining_penalty = max_steps - step_count
            reward += proximity_bonus - remaining_penalty

        return reward

    def is_done(self, agent_id):
        """Override in child classes (default raises error)."""
        raise NotImplementedError(
            "Please implement is_done() in the child class.")

    def _get_obs(self):
        """Override in child classes if you need actual observations."""
        return np.zeros(self.observation_space.shape, dtype=np.float32)

    def _get_info(self):
        return {
            "success": int(self.is_done(self.intelligent_agent_id))
        }
