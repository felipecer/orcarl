"""Metro-station scenario.

World file: ``orca_rl/simulator/worlds/metro/metro_level_0.yaml``. Its ``simulation``
block carries the usual engine settings; its ``metro`` block carries the
parametric geometry, the crowd and the robot settings. Obstacles, agents and
map bounds are generated here from the ``metro`` block before the engine is
built, so the YAML never lists coordinates by hand.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import yaml
from rvo2_rl.rl import ObsMode

from orca_rl.environments.metro.crowd import CrowdManager
from orca_rl.environments.metro.layout import build_layout
from orca_rl.environments.metro.zones import Profile
from orca_rl.environments.base import RVOBaseEnv2
from orca_rl.simulator.models.messages import (AgentAppearanceMessage,
                                       DecorationsProcessedMessage,
                                       GoalPositionUpdatedMessage)
from orca_rl.simulator.models.simulation import Simulation as SimulationModel


DOOR_OPEN_C = [40, 160, 70]
DOOR_CLOSED_C = [200, 40, 40]
HATCH_DARK = ([78, 80, 90], [120, 122, 132])     # departing / arriving: fill, hatch
HATCH_LIGHT = ([168, 170, 178], [140, 142, 150])  # no train
HATCH_STEP = 0.8                                  # m between hatch lines


def hatch_lines(rect, step: float):
    """Diagonal segments (slope 1) clipped to the rectangle (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = rect
    out = []
    b = y0 - x1 + step / 2.0
    while b < y1 - x0:
        xa, xb = max(x0, y0 - b), min(x1, y1 - b)
        if xb > xa:
            out.append([(xa, xa + b), (xb, xb + b)])
        b += step
    return out


def train_decorations(base, train, elevator=None):
    """The layout's decorations with the doors coloured by the train (and
    elevator) state and, while a vehicle is away or moving, its body hatched
    with a label."""
    decos = []
    for d in base:
        if d.get("door"):
            d = dict(d, color=DOOR_OPEN_C if train.doors_open else DOOR_CLOSED_C, width=6)
        elif d.get("elev_door") and elevator is not None:
            d = dict(d, color=DOOR_OPEN_C if elevator.doors_open else DOOR_CLOSED_C, width=6)
        decos.append(d)
    _hatch(decos, base, train, "car_body", 18)
    if elevator is not None:
        _hatch(decos, base, elevator, "elev_body", 12)
    return decos


def _hatch(decos, base, vehicle, flag, size):
    if not vehicle.hatched:
        return
    fill, line = HATCH_LIGHT if vehicle.state == "empty" else HATCH_DARK
    text, _ = vehicle.label()
    for d in base:
        if not d.get(flag):
            continue
        px = [p[0] for p in d["points"]]
        py = [p[1] for p in d["points"]]
        rect = (min(px), min(py), max(px), max(py))
        decos.append({"kind": "polygon", "points": d["points"], "color": fill})
        for seg in hatch_lines(rect, HATCH_STEP):
            decos.append({"kind": "line", "points": seg, "color": line, "width": 2})
        if text and flag == "elev_body":
            # The cabin is small: the label goes beside it.
            decos.append({"kind": "text", "points": [(rect[2] + 0.5, (rect[1] + rect[3]) / 2.0)],
                          "text": text, "size": size, "anchor": "w", "color": [40, 40, 50]})
        elif text:
            decos.append({"kind": "text", "points": [((rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0)],
                          "text": text, "size": size, "anchor": "c",
                          "color": [255, 255, 255] if vehicle.state != "empty" else [40, 40, 50]})


class MetroStationEnv(RVOBaseEnv2):

    def __init__(self, config_file=None, render_mode="rgb_array", seed=None, step_mode='min_dist',
                 use_lidar=False, use_obs_mask=True, mode=ObsMode.Cartesian):
        self.crowd = None
        super().__init__(config_file=config_file, render_mode=render_mode, seed=seed,
                         step_mode=step_mode, use_lidar=use_lidar, use_obs_mask=use_obs_mask, mode=mode)

    # ----------------------------------------------------------------- config
    def _load_config(self, config_file):
        with open(config_file, "r") as fh:
            raw = yaml.safe_load(fh)
        sim = copy.deepcopy(raw["simulation"])
        metro = raw.get("metro", {}) or {}
        self.metro_cfg = metro
        self.layout = build_layout(metro.get("geometry"))
        crowd_cfg = metro.get("crowd", {}) or {}
        pool = int(crowd_cfg.get("pool_size", 700))

        # Map bounds: symmetric about the origin (the renderer centres (0, 0)).
        bx0, by0, bx1, by1 = self.layout.bounds
        margin = float(metro.get("render", {}).get("margin", 1.5))
        hx = max(abs(bx0), abs(bx1)) + margin
        hy = max(abs(by0), abs(by1)) + margin
        ms = sim.get("map_settings", {}) or {}
        ms.setdefault("cell_size", 20)
        cs = int(ms["cell_size"])
        # Whole pixels per half extent, so the window is even-sized (video codecs).
        hx, hy = math.ceil(hx * cs) / cs, math.ceil(hy * cs) / cs
        ms.update({"x_min": -hx, "x_max": hx, "y_min": -hy, "y_max": hy})
        ms.setdefault("show_goals", "intelligent_agent")
        sim["map_settings"] = ms

        sim["obstacles"] = [{"name": "polygon", "vertices": [list(p) for p in poly]}
                            for poly in self.layout.obstacles]
        # Agent 0 is the robot; agents 1..pool are the crowd pool. All start
        # parked outside the map; CrowdManager brings them in.
        defaults = dict(sim["agent_defaults"])
        spacing = float(crowd_cfg.get("parking_spacing", 2.0))
        park_y = float(crowd_cfg.get("parking_y", 60.0))
        positions = [[-0.5 * spacing * 60 + spacing * (i % 60), park_y + spacing * (i // 60)]
                     for i in range(pool + 1)]
        sim["agents"] = [
            {"agent_defaults": defaults,
             "pattern": {"name": "explicit", "count": 1, "positions": [positions[0]]},
             "goals": {"radius": 0.4, "pattern": {"name": "explicit", "count": 1,
                                                  "positions": [positions[0]]}}},
            {"agent_defaults": defaults,
             "pattern": {"name": "explicit", "count": pool, "positions": positions[1:]},
             "goals": {"radius": 0.4, "pattern": {"name": "explicit", "count": pool,
                                                  "positions": positions[1:]}}},
        ]
        sim["intelligent_agent_id"] = 0
        term = metro.get("termination", {}) or {}
        if term.get("max_steps") is not None:
            sim["max_steps"] = int(term["max_steps"])
        self.on_robot_settled = bool(term.get("on_robot_settled", False))
        self.world_config = SimulationModel(**sim)

    def _init_simulator(self, use_lidar=False, use_obs_mask=False, mode=ObsMode.Cartesian):
        super()._init_simulator(use_lidar=use_lidar, use_obs_mask=use_obs_mask, mode=mode)
        metro = self.metro_cfg
        ad = self.world_config.agent_defaults
        self.crowd = CrowdManager(
            self.engine, self.layout, metro.get("crowd", {}), metro.get("robot", {}),
            robot_id=self.world_config.intelligent_agent_id,
            time_step=self.world_config.time_step, seed=self.seed_val,
            zones_cfg=metro.get("zones"),
            robot_profile=Profile(ad.time_horizon, ad.time_horizon_obst, ad.neighbor_dist),
            train_cfg=metro.get("train"), elevator_cfg=metro.get("elevator"))
        self._deco_key = None
        if self.renderer is not None:
            rcfg = metro.get("render", {}) or {}
            if hasattr(self.renderer, "label_agents"):
                self.renderer.label_agents = rcfg.get("labels", "intelligent")
                self.renderer.show_grid = bool(rcfg.get("grid", False))
                self.renderer.show_goals = self.world_config.map_settings.show_goals
            self._update_decorations()
            self._notify_appearance()

    # -------------------------------------------------------------- gym API
    def step(self, action):
        self.crowd.update()
        return super().step(action)

    def _after_engine_step(self):
        self.crowd.enforce_closed_doors()

    def reset(self, seed=None, options=None):
        if self.engine is None:
            raise RuntimeError("Simulator is not initialized.")
        self.engine.reset()
        # Reseed only on an explicit seed; otherwise the crowd RNG carries on, so
        # successive episodes differ (the constructor already seeded it).
        self.crowd.reset(seed)
        self._warm_up()
        if self.renderer is not None and hasattr(self.renderer, "reset_trajectories"):
            self.renderer.reset_trajectories()
        if self.renderer is not None:
            self._update_decorations()
        return self._get_obs(), self._get_info()

    def _warm_up(self):
        """Run the station, uncounted, until the robot enters: the first train
        arrives meanwhile, so the episode's step count starts with a live
        platform. The crowd's own clock keeps running (the train cycle uses it)."""
        limit = 2 * int(round(self.crowd.robot_spawn_t / self.crowd.dt)) + 1
        for _ in range(limit):
            if self.crowd.robot_spawned:
                break
            self.crowd.update()
            self.engine.set_pref_vel_all_agents()
            self.engine.step()
            self.crowd.enforce_closed_doors()
        self.engine.wrapper.reset_step_count()
        self.engine.current_step = 0

    def render(self):
        if self.renderer is not None:
            self._update_decorations()
            self._notify_appearance()
        return super().render()

    def _update_decorations(self):
        """Resend the decorations when the train's drawing changes (state or countdown)."""
        tr, ev = self.crowd.train, self.crowd.elevator
        key = (tr.state, tr.version, tr.label(), ev.state, ev.version, ev.label())
        if key == self._deco_key:
            return
        self._deco_key = key
        self.notify_observers(DecorationsProcessedMessage(
            step=-1, decorations=train_decorations(self.layout.decorations, tr, ev)))

    def agent_markers(self):
        """Drawing-only figures: a pin over the robot, a guard figure for each guard."""
        markers = {aid: "guard" for aid in self.crowd.guard_ids}
        markers[self.intelligent_agent_id] = "pin"
        return markers

    def _notify_appearance(self):
        if hasattr(self.renderer, "agent_markers"):
            self.renderer.agent_markers = self.agent_markers()
        beh, rad = self.crowd.appearance()
        self.notify_observers(AgentAppearanceMessage(
            step=self.engine.get_step_count(), inactive=set(self.crowd.inactive_ids()),
            behaviours=beh, radii=rad))
        rid = self.intelligent_agent_id
        self.notify_observers(GoalPositionUpdatedMessage(
            step=self.engine.get_step_count(), goal_id=rid,
            new_position=self.engine.agent_goals[rid]))

    def _get_obs(self):
        return self.engine.get_obs(self.intelligent_agent_id)

    def is_done(self, agent_id=0):
        return bool(self.on_robot_settled and self.crowd is not None and self.crowd.robot_settled())

    def calculate_reward(self, agent_id, done, truncated):
        """The reward of ``RVOBaseEnv2``, with route progress in place of
        the normalised goal distance, since the robot's goal is its current
        waypoint. ms = max_steps.

        Per step: -1. Boarding: +2 ms plus 2 ms (fraction saved)^1.5.
        Truncation: ms * progress - (ms - steps).
        """
        step_count = self.engine.get_step_count()
        ms = float(self.max_step_count)
        reward = -1.0
        if done:
            saved = max(ms - step_count, 0.0) / ms
            return reward + 2.0 * ms + 2.0 * ms * saved ** 1.5
        if truncated:
            reward += ms * self.crowd.robot_progress() - (ms - step_count)
        return reward

    def _get_info(self):
        info = {"success": int(self.crowd is not None and self.crowd.robot_settled())}
        if self.crowd is not None:
            info.update(self.crowd.summary())
        return info

    # ------------------------------------------------------------ recorder
    def recorder_decorations(self):
        return train_decorations(self.layout.decorations, self.crowd.train, self.crowd.elevator)

    def recorder_inactive_ids(self):
        return set(self.crowd.inactive_ids())
