"""Crowd logic of the metro-station scenario.

RVO2 keeps a fixed number of agents, so the scenario owns a *pool* of agents
parked far outside the map with ``max_speed = 0``. Appearing means teleporting
a parked agent to its spawn point and giving it parameters and a route;
retiring means sending it back to its parking slot.

Every agent follows a route of waypoints. The current waypoint is written as
the agent's RVO2 goal, so the wrapper's own preferred-velocity computation
(unit direction to goal × max_speed) drives the motion. Stopping is done by
setting ``max_speed`` to 0.

States: ``parked`` (in the pool), ``walking`` (following its route),
``inside`` (past a door threshold, heading for its standing spot) and
``settled`` (standing still in the car until the episode ends).

Agent kinds:

* ``down``  — appears in the hall's north half, walks down the down lane of
  the L-shaped staircase and, on entering the platform, draws a door; it
  boards and stays inside.
* ``up``    — appears on the platform and leaves it, through the exit corridor
  or up the staircase's up lane to the transfer stair.
* ``robot`` — the intelligent agent; follows a ``down`` route.
* ``stay``  — on an arriving train and staying on board (see below). Passengers
  on board who alight are ``up`` agents whose route starts at their door.

Zones. Once per step every walking or inside agent is classified into a zone
(``zones.py``). On a zone change, and only then, its time horizons and
neighbour distance are set from its base profile through the zone's
parameters (platform < door front < car interior in tolerance; neutral zones
restore the base profile), and its speed cap is set (stair zones cap it).

Door choice. On entering the platform an agent draws a door with probability
proportional to exp(-cost / temperature), where the cost adds the walking
time, the queue at the door, the load of its car and a penalty for a car other
than its preferred one (drawn at spawn). While walking to the door it revisits
the choice periodically and switches when another door is cheaper by more
than a hysteresis margin.

Inside a car. Each car has a grid of standing spots; spots in the door zone
are never reserved. On crossing the threshold the agent reserves the free spot
that is near its door along the car and deep inside, and walks to it. An agent
that stalls outside the door zone settles where it is; one that stalls in the
door zone chooses another spot, and after ``max_replans`` attempts settles
there.

Train cycle (``train.py``). The train arrives, waits with closed doors,
opens them for alighting only, then for alighting and boarding, closes them
once no one is in a door, departs and comes back after the headway. Boarders
wait at their door's approach point while boarding is not allowed: each
stops near it, or behind a stalled queue, and stands on its spot (pushed past
``hold_slack`` it takes the new place). While no train is boarding, the
platform zones use the ``zones.no_train`` parameters. On
departure every agent inside a car leaves with the train and returns to the
pool. With ``train.enabled: false`` the doors stay open for the whole episode.

On board on arrival. Each arriving train (the first ``first_arrival`` s
after ``reset``) fills a share of each car's spots with passengers. Some alight: each starts at a
random time within a short window after the doors open and walks out through
the nearest door of its car to the exit or to the transfer stair, then
retires. The rest stay. For a while after the doors open, staying passengers
are drawn one at a time, more often the ones near a door, and each moves to a
free spot close by, often one farther from the doors, to make room.

Waiting areas (``landing.py``). The platform and the elevator entry each keep
a state derived from their vehicle (empty, closed, let_out, boarding,
closing). During ``let_out`` (the first seconds with open doors) people only
alight, and those waiting near a door are drawn one at a time, more often the
ones in front of it, and step aside to a spot beside the door; then boarding
starts. The yellow line along the platform edge is an obstacle except in front
of the doors; while the doors are shut nobody stands on it.

Elevator. In front of the third car, at the end of a short entry corridor. It
runs the train's cycle with its own times. Each trip brings a few passengers,
who all get off and walk to the train (``down`` agents); a share
(``elevator_share``) of those leaving the platform take it up: they wait in
the entry, board when it allows, and retire when it departs.

Security guards. Two static agents at fixed points by the platform's back
wall. A share (``guard_share``) of the people coming down the staircase walk to
one of them, stand there a few seconds and then leave the platform like an
``up`` agent (exit, transfer stair or elevator); none of them boards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from rvo2_rl.rvo2 import Vector2

from orca_rl.environments.metro.landing import LET_OUT, Landing
from orca_rl.environments.metro.layout import ZONE_PRIORITY, Door, MetroLayout
from orca_rl.environments.metro.train import (ARRIVED, CLOSED, CLOSING, DEFAULT_ELEVATOR,
                                                      DEPARTING, Train)
from orca_rl.environments.metro.zones import NEUTRAL, Profile, ZoneMap, load_zone_params

Point = Tuple[float, float]

PARKED, WALKING, INSIDE, SETTLED = "parked", "walking", "inside", "settled"

BEHAVIOURS_FILE = (Path(__file__).resolve().parents[2]
                   / "simulator" / "models" / "behaviours" / "ORCA" / "behaviours.yaml")

DEFAULT_CROWD = {
    "pool_size": 700,
    "parking_y": 60.0,
    "parking_spacing": 2.0,
    "down_rate": 1.5,            # persons / s entering the hall's down half
    "up_rate": 0.08,             # persons / s appearing on the platform to leave it
    "up_exit_share": 0.8,        # the rest go up the staircase to the transfer stair
    "spawn_clearance": 0.75,     # m, minimum distance to any active agent
    "speed_mean": 1.34,          # m/s, flat walking speed (Weidmann)
    "speed_std": 0.26,
    "speed_min": 0.8,
    "speed_max": 1.9,
    "stair_speed_down": [0.60, 0.75],   # m/s, horizontal progress on the stair
    "stair_speed_up": [0.50, 0.65],
    "radius": [0.20, 0.30],
    # ORCA reactivity is taken from the named profiles in behaviours.yaml.
    "profiles": {"shy": 0.20, "tense": 0.20, "assertive": 0.25,
                 "aggressive": 0.15, "non-reactive": 0.10, "impulsive": 0.10},
    "time_horizon_scale": 0.15,  # profile horizons (12–90 s) scaled to crowd range
    "time_horizon_obst": 2.0,
    "car_weights": [0.25, 0.40, 0.25, 0.10],   # preferred car; car 2 faces the staircase
    "waypoint_radius": 0.5,
    "turn_radius": 0.8,          # landing turn of the down path
    "door_radius": 0.4,
    "inside_target_radius": 0.3,
    "occupied_radius": 0.6,
    "stall_speed": 0.15,
    "stall_time": 1.5,
    "door_stall_time": 2.0,      # stalled in a door zone: choose another spot
    "max_replans": 3,
    "wait_radius": 2.0,          # m; a boarder waiting for the doors stops within it of the approach
    "queue_extra": 2.0,          # m; beyond wait_radius, a boarder stalled this close also waits
    "queue_stall_time": 1.0,     # s stalled near the door before it joins the wait
    "hold_slack": 0.3,           # m; a waiting agent pushed this far takes its new place
    "hold_speed": 0.3,           # m/s; speed cap while waiting
    "spot_depth_weight": 1.5,    # prefer spots away from the doors
    "spot_noise": 0.3,
    "onboard": {},               # passengers on each arriving train; see DEFAULT_ONBOARD
    "make_way": {},              # stepping aside while people alight; see DEFAULT_MAKE_WAY
    "elevator_share": 0.1,       # of those leaving the platform, they take the elevator up
    "guard_share": 0.06,         # of those coming down the staircase, they ask a guard and leave
    "guard_time": [2.0, 5.0],    # s standing with the guard
    "guard_radius": 0.3,
}

DEFAULT_MAKE_WAY = {
    "rate": 1.0,                 # draws / s per door while people alight (let_out)
    "radius": 2.5,               # m from a door's approach point: who may be drawn
    "door_scale": 1.0,           # m; who moves: weight exp(-|x - door x| / door_scale)
    "side_clear": 0.4,           # m beyond the door edge where the new place starts
    "side_spread": 1.0,          # m; the new place is drawn up to this far beyond side_clear
    "speed": 0.8,                # m/s while stepping aside
}

DEFAULT_ONBOARD = {
    "fill": 0.85,                # share of each car's spots occupied on arrival; 0 disables
    "alight_share": 0.5,         # they alight; the rest stay on board
    "exit_share": 0.5,           # alighting: to the exit; the rest to the transfer stair
    "alight_window": 10.0,       # s after the doors open; each alighting passenger starts in it
    "shuffle_time": 30.0,        # s after the doors open during which staying passengers make room
    "shuffle_rate": 0.5,         # moves / s per car
    "shuffle_radius": 2.0,       # m; a move goes to a free spot within this distance
    "away_prob": 0.6,            # a move goes to a spot farther from the doors
    "door_scale": 1.5,           # m; who moves is drawn with weight exp(-d_door / door_scale)
}

DEFAULT_DOOR_CHOICE = {
    "queue_s": 4.0,              # s per person queuing at the door
    "car_load_s": 20.0,          # s at full car load
    "other_car_s": 30.0,         # s for a car other than the preferred one
    "temperature": 4.0,          # s; softmax temperature
    "reconsider_period": 1.0,    # s
    "reconsider_min_dist": 3.0,  # m to the door's approach point
    "reconsider_hysteresis": 4.0,  # s of cost gain needed to switch
}

DEFAULT_ROBOT = {
    # s after reset when the robot enters (the episode's step count starts there),
    # or "random": drawn so that the next train arrives U(0, max) s after the robot
    # enters, from a train arriving right then to one that has just left.
    "spawn_time": "random",
    "max_speed": 1.34,
    "radius": 0.25,
    "stair_speed": 0.70,
    "car": None,      # 1-based car index, or None to draw it like a passenger
    "door": None,     # 1-based door index within the car, or None
}


@dataclass
class AgentState:
    aid: int
    kind: str = ""
    status: str = PARKED
    park: Point = (0.0, 0.0)
    route: List[Point] = field(default_factory=list)
    radii: List[float] = field(default_factory=list)
    idx: int = 0
    speed: float = 0.0
    stair_speed: float = 0.0
    radius: float = 0.25
    behaviour: str = "default"
    car: int = -1
    door: int = -1
    spot: int = -1                       # reserved spot index within st.car, -1 if none
    replans: int = 0
    next_reconsider: int = 0             # step at which the door choice may be revisited
    fixed_door: bool = False             # robot with car and door set in the YAML
    zone: str = "outside"
    base: Optional[Profile] = None       # sampled profile, restored in neutral zones
    applied: Optional[Profile] = None    # profile last written to RVO2
    pref_car: int = -1
    dest: str = ""                       # "exit" | "transfer" for up agents
    door_obj: Optional[Door] = None      # chosen door (None before platform entry)
    target: Optional[Point] = None
    stall_steps: int = 0
    onboard: str = ""                    # "alight" | "stay" for passengers on an arriving train
    doorway_steps: int = 0               # steps stalled in a doorway while the doors close
    holding: bool = False                # standing still near its door until boarding opens
    anchor: Optional[Point] = None       # where it holds; follows it when pushed past hold_slack
    aside_moving: bool = False           # walking to its place beside the door (make way)
    consult_until: int = -1              # step at which it leaves the guard (-1: not with one)


def door_cost(dist: float, speed: float, queue: float, load: float, other_car: bool,
              params: dict) -> float:
    """Cost (s) of a door: walking time + queue at the door + car load + not the preferred car."""
    return (dist / max(speed, 1e-6) + params["queue_s"] * queue
            + params["car_load_s"] * load + params["other_car_s"] * float(other_car))


def door_probabilities(costs, temperature: float) -> np.ndarray:
    """Softmax over negative costs: P(d) proportional to exp(-cost(d) / temperature)."""
    c = np.asarray(costs, dtype=float)
    z = -(c - c.min()) / max(temperature, 1e-9)
    w = np.exp(z)
    return w / w.sum()


def load_profiles(path: Path = BEHAVIOURS_FILE) -> Dict[str, dict]:
    with open(path, "r") as fh:
        data = yaml.safe_load(fh)
    return data.get("orcabehaviours", {})


class CrowdManager:
    def __init__(self, engine, layout: MetroLayout, crowd_cfg: dict, robot_cfg: dict,
                 robot_id: int, time_step: float, seed: Optional[int] = None,
                 zones_cfg: Optional[dict] = None, robot_profile: Optional[Profile] = None,
                 train_cfg: Optional[dict] = None, elevator_cfg: Optional[dict] = None):
        self.engine = engine
        self.layout = layout
        self.cfg = dict(DEFAULT_CROWD)
        self.cfg.update(crowd_cfg or {})
        self.door_cfg = dict(DEFAULT_DOOR_CHOICE)
        self.door_cfg.update(self.cfg.get("door_choice") or {})
        self.onboard_cfg = dict(DEFAULT_ONBOARD)
        self.onboard_cfg.update(self.cfg.get("onboard") or {})
        self._alight_queue: List[Tuple[int, int]] = []
        self._shuffle_credit = 0.0
        self._open_step = 0
        self.make_way_cfg = dict(DEFAULT_MAKE_WAY)
        self.make_way_cfg.update(self.cfg.get("make_way") or {})
        self.train = Train(train_cfg, time_step)
        self.elevator = Train(elevator_cfg, time_step, name="ASCENSOR", defaults=DEFAULT_ELEVATOR)
        # Spot tables cover the train's cars and, last, the elevator cabin.
        self._cars = list(layout.cars) + [layout.elevator]
        self.cabin_idx = len(layout.cars)
        self.platform = Landing("platform", self.train, list(layout.cars), layout.platform,
                                layout.yellow_y, +1)
        self.elevator_landing = Landing("elevator", self.elevator, [layout.elevator],
                                        layout.elevator_hall, layout.elevator_hall[3], -1)
        self._elev_queue: List[Tuple[int, int]] = []
        self._cabin_n = 0
        self.guard_ids: List[int] = []
        self.robot_departed = False
        self.door_list = layout.doors
        self.door_gid = {(d.car, d.index): k for k, d in enumerate(self.door_list)}
        self._queue = [0] * len(self.door_list)
        self._load = [0.0] * len(layout.cars)
        self.robot_cfg = dict(DEFAULT_ROBOT)
        self.robot_cfg.update(robot_cfg or {})
        self.robot_id = robot_id
        self.robot_base = robot_profile or Profile(2.0, 2.0, 5.0)
        self.zone_map = ZoneMap(layout.zones, ZONE_PRIORITY)
        self.zone_params, self.floors, self.no_train_params = load_zone_params(zones_cfg)
        self._train_here = True
        self.dt = time_step
        self.profiles = load_profiles()
        names = [n for n in self.cfg["profiles"] if n in self.profiles]
        w = np.array([self.cfg["profiles"][n] for n in names], dtype=float)
        self.profile_names, self.profile_w = names, w / w.sum()
        self.rng = np.random.default_rng(seed)
        n = engine.sim.get_num_agents()
        self.agents = [AgentState(aid=i, park=self.parking_slot(i)) for i in range(n)]
        self.step_count = 0
        self.down_credit = 0.0
        self.up_credit = 0.0
        self.counts = {"spawned_down": 0, "spawned_up": 0, "retired_exit": 0,
                       "retired_transfer": 0, "door_replans": 0, "door_zone_settles": 0,
                       "pool_exhausted": 0, "onboard_alight": 0, "onboard_stay": 0,
                       "onboard_moves": 0, "trains": 0, "departed": 0, "forced_close": 0,
                       "rode_on": 0, "backed_out": 0, "edge_clamps": 0, "hold_s": 0.0,
                       "make_way_moves": 0, "elevator_trips": 0, "elevator_arrivals": 0,
                       "retired_elevator": 0, "elevator_rode_on": 0, "elevator_clamps": 0,
                       "guard_visits": 0, "guard_left": 0}
        self.boarded_per_car = [0] * len(layout.cars)
        self.robot_spawned = False
        self.spot_owner: List[List[int]] = [[-1] * len(c.spots) for c in self._cars]
        self.reset(seed)

    # ------------------------------------------------------------------ setup
    def parking_slot(self, aid: int) -> Point:
        s = self.cfg["parking_spacing"]
        return (-0.5 * s * 60 + s * (aid % 60), self.cfg["parking_y"] + s * (aid // 60))

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.down_credit = 0.0
        self.up_credit = 0.0
        self.robot_spawned = False
        for k in self.counts:
            self.counts[k] = 0
        for st in self.agents:
            self._park(st)
        self.spot_owner = [[-1] * len(c.spots) for c in self._cars]
        self._alight_queue = []
        self._elev_queue = []
        self.platform.credit = self.elevator_landing.credit = 0.0
        self._place_guards()
        self._shuffle_credit = 0.0
        self.boarded_per_car = [0] * len(self.layout.cars)
        self.robot_departed = False
        self.train.reset()
        self.robot_spawn_t, self.next_train_at_entry = self._draw_spawn_time()
        self._train_here = self._boarding_now()
        if not self.train.enabled or self.train.state == ARRIVED:
            self._on_arrival()          # otherwise the first train arrives in update()
        self.elevator.reset()
        if self.elevator.enabled and self.elevator.state == ARRIVED:
            self._on_elevator_arrival()

    # -------------------------------------------------------------- RVO2 glue
    @property
    def sim(self):
        return self.engine.sim

    def _set_goal(self, aid: int, p: Point):
        self.engine.wrapper.set_goal(aid, Vector2(float(p[0]), float(p[1])))
        self.engine.agent_goals[aid] = (float(p[0]), float(p[1]))

    def _pos(self, aid: int) -> Point:
        v = self.sim.get_agent_position(aid)
        return (v.x(), v.y())

    def _vel(self, aid: int) -> float:
        v = self.sim.get_agent_velocity(aid)
        return math.hypot(v.x(), v.y())

    def _park(self, st: AgentState):
        self._release_spot(st)
        st.replans = 0
        st.status, st.kind, st.route, st.radii, st.idx = PARKED, "", [], [], 0
        st.car = st.door = st.pref_car = -1
        st.dest = ""
        st.next_reconsider, st.fixed_door = 0, False
        st.zone, st.base, st.applied = "outside", None, None
        st.door_obj = None
        st.target, st.stall_steps = None, 0
        st.onboard = ""
        st.doorway_steps = 0
        st.holding = False
        st.anchor = None
        st.aside_moving = False
        st.consult_until = -1
        self.sim.set_agent_position(st.aid, Vector2(*st.park))
        self.sim.set_agent_velocity(st.aid, Vector2(0.0, 0.0))
        self.sim.set_agent_max_speed(st.aid, 0.0)
        self._set_goal(st.aid, st.park)

    def _activate(self, st: AgentState, kind: str, pos: Point, route: List[Point],
                  radii: List[float], robot: bool = False):
        cfg = self.cfg
        if robot:
            st.speed = float(self.robot_cfg["max_speed"])
            st.stair_speed = float(self.robot_cfg["stair_speed"])
            st.radius = float(self.robot_cfg["radius"])
            st.behaviour = "robot"
            st.base = self.robot_base
        else:
            st.speed = float(np.clip(self.rng.normal(cfg["speed_mean"], cfg["speed_std"]),
                                     cfg["speed_min"], cfg["speed_max"]))
            lo, hi = cfg["stair_speed_down"] if kind == "down" else cfg["stair_speed_up"]
            st.stair_speed = float(self.rng.uniform(lo, hi))
            st.radius = float(self.rng.uniform(*cfg["radius"]))
            st.behaviour = str(self.rng.choice(self.profile_names, p=self.profile_w))
            prof = self.profiles[st.behaviour]
            st.base = Profile(prof["time_horizon"] * cfg["time_horizon_scale"],
                              cfg["time_horizon_obst"], prof["neighbor_dist"])
            self.sim.set_agent_max_neighbors(st.aid, prof["max_neighbors"])
        st.kind, st.status = kind, WALKING
        st.route, st.radii, st.idx = route, radii, 0
        st.stall_steps = 0
        self.sim.set_agent_radius(st.aid, st.radius)
        self.sim.set_agent_position(st.aid, Vector2(*pos))
        self.sim.set_agent_velocity(st.aid, Vector2(0.0, 0.0))
        self._set_goal(st.aid, route[0])
        st.zone = "outside"
        self._enter_zone(st, pos, force=True)

    # ----------------------------------------------------------------- routes
    def _free(self, p: Point, clearance: float) -> bool:
        for st in self.agents:
            if st.status == PARKED:
                continue
            q = self._pos(st.aid)
            if math.hypot(p[0] - q[0], p[1] - q[1]) < clearance:
                return False
        return True

    def _draw_car(self) -> int:
        w = np.array(self.cfg["car_weights"][:len(self.layout.cars)], dtype=float)
        return int(self.rng.choice(len(w), p=w / w.sum()))

    # ------------------------------------------------------------ door choice
    def _measure_doors(self):
        """Queue per door and load per car, in one sweep over the agents."""
        q = [0] * len(self.door_list)
        n = [0] * len(self.layout.cars)
        cab = 0
        for st in self.agents:
            if st.car == self.cabin_idx:
                cab += int(st.status in (INSIDE, SETTLED))
                continue
            if st.status == SETTLED and st.car >= 0:
                n[st.car] += 1
            elif st.status in (WALKING, INSIDE) and st.door_obj is not None:
                n[st.car] += 1
                d = st.door_obj
                if st.status == WALKING:
                    q[self.door_gid[(d.car, d.index)]] += 1
                else:
                    p = self._pos(st.aid)
                    car = self.layout.cars[st.car]
                    if self.layout.car_containing(*p) != st.car or car.in_door_zone(*p):
                        q[self.door_gid[(d.car, d.index)]] += 1
        self._queue = q
        self._cabin_n = cab
        self._load = [n[c] / max(1, car.capacity) for c, car in enumerate(self.layout.cars)]

    def _candidate_doors(self, st: AgentState) -> List[Door]:
        if st.kind == "robot" and self.robot_cfg["car"] is not None:
            return list(self.layout.cars[st.pref_car].doors)
        return self.door_list

    def _door_costs(self, st: AgentState, p: Point, doors: List[Door]) -> List[float]:
        out = []
        for d in doors:
            q = self._queue[self.door_gid[(d.car, d.index)]]
            if d is st.door_obj:
                q -= 1                      # do not count oneself
            dist = math.hypot(d.approach[0] - p[0], d.approach[1] - p[1])
            out.append(door_cost(dist, st.speed, q, self._load[d.car], d.car != st.pref_car,
                                 self.door_cfg))
        return out

    def _reconsider_steps(self) -> int:
        return max(1, int(round(self.door_cfg["reconsider_period"] / self.dt)))

    def _choose_door_on_platform(self, st: AgentState, p: Point):
        doors = self._candidate_doors(st)
        prob = door_probabilities(self._door_costs(st, p, doors), self.door_cfg["temperature"])
        d = doors[int(self.rng.choice(len(doors), p=prob))]
        self._assign_door(st, d)
        st.next_reconsider = self.step_count + self._reconsider_steps()

    def _reconsider_door(self, st: AgentState, p: Point):
        dc = self.door_cfg
        cur = st.door_obj
        if (st.fixed_door or cur is None or self.step_count < st.next_reconsider
                or st.idx != len(st.route) - 2):
            return
        st.next_reconsider = self.step_count + self._reconsider_steps()
        if math.hypot(cur.approach[0] - p[0], cur.approach[1] - p[1]) <= dc["reconsider_min_dist"]:
            return
        doors = self._candidate_doors(st)
        costs = self._door_costs(st, p, doors)
        k = int(np.argmin(costs))
        c_cur = costs[doors.index(cur)]
        if doors[k] is not cur and costs[k] < c_cur - dc["reconsider_hysteresis"]:
            d = doors[k]
            st.door_obj, st.car, st.door = d, d.car, d.index
            st.route[-2:] = [d.approach, d.threshold]
            self._set_goal(st.aid, d.approach)

    def _assign_door(self, st: AgentState, d: Door):
        st.door_obj, st.car, st.door = d, d.car, d.index
        st.route = st.route + [d.approach, d.threshold]
        st.radii = st.radii + [self.cfg["waypoint_radius"], self.cfg["door_radius"]]

    def _down_route(self):
        r = self.cfg["waypoint_radius"]
        route = list(self.layout.down_path)
        radii = [r] * len(route)
        radii[1] = self.cfg["turn_radius"]   # landing turn
        return route, radii

    def _spawn_down(self) -> bool:
        L = self.layout
        st = self._take_parked()
        if st is None:
            return False
        x0, y0, x1, y1 = L.down_spawn
        pos = (self.rng.uniform(x0, x1), self.rng.uniform(y0, y1))
        if not self._free(pos, self.cfg["spawn_clearance"]):
            return False
        route, radii = self._down_route()
        if self.layout.guards and self.rng.random() < self.cfg["guard_share"]:
            k = int(self.rng.integers(len(self.layout.guards)))
            route, radii = route + [self.layout.guard_attend[k]], radii + [self.cfg["waypoint_radius"]]
            self._activate(st, "down", pos, route, radii)
            st.dest = "guard"
        else:
            self._activate(st, "down", pos, route, radii)
        st.pref_car = self._draw_car()
        self.counts["spawned_down"] += 1
        return True

    def _spawn_up(self) -> bool:
        L, cfg = self.layout, self.cfg
        st = self._take_parked()
        if st is None:
            return False
        px0, py0, px1, py1 = L.platform
        pos = (self.rng.uniform(px0 + 3.0, px1 - 3.0), self.rng.uniform(py0 + 1.0, py1 - 0.5))
        if not self._free(pos, cfg["spawn_clearance"] + 0.25):
            return False
        dest = self._draw_up_dest(cfg["up_exit_share"])
        route, radii = self._up_route(dest)
        self._activate(st, "up", pos, route, radii)
        st.dest = dest
        self.counts["spawned_up"] += 1
        return True

    def _spawn_robot(self) -> bool:
        L = self.layout
        st = self.agents[self.robot_id]
        pos = L.robot_spawn
        if not self._free(pos, self.cfg["spawn_clearance"]):
            return False
        rc = self.robot_cfg
        route, radii = self._down_route()
        self._activate(st, "robot", pos, route, radii, robot=True)
        st.pref_car = self._draw_car() if rc["car"] is None else int(rc["car"]) - 1
        if rc["car"] is not None and rc["door"] is not None:
            # robot.door: 1-based within the car, left to right
            doors = sorted(L.cars[st.pref_car].doors, key=lambda d: d.x)
            self._assign_door(st, doors[int(rc["door"]) - 1])
            st.fixed_door = True
        self.robot_spawned = True
        return True

    # ----------------------------------------------------- on board on arrival
    def _nearest_door(self, car_idx: int, p: Point) -> Door:
        return min(self.layout.cars[car_idx].doors,
                   key=lambda d: math.hypot(d.threshold[0] - p[0], d.threshold[1] - p[1]))

    def _door_dist(self, st: AgentState, p: Point) -> float:
        d = self._nearest_door(st.car, p)
        return math.hypot(d.threshold[0] - p[0], d.threshold[1] - p[1])

    def _on_arrival(self):
        """A train has stopped at the platform: count it and board its passengers."""
        self.counts["trains"] += 1
        hold = float(self.train.cfg["hold_closed"]) if self.train.enabled else 0.0
        self._open_step = self.step_count + int(round(hold / self.dt))
        self._shuffle_credit = 0.0
        self._spawn_onboard()

    def _spawn_onboard(self):
        oc, cfg = self.onboard_cfg, self.cfg
        fill = float(oc["fill"])
        if fill <= 0:
            return
        r = cfg["waypoint_radius"]
        n_steps = max(1, int(round(float(oc["alight_window"]) / self.dt)))
        for c, car in enumerate(self.layout.cars):
            n = min(len(car.spots), int(round(fill * len(car.spots))))
            for k in self.rng.choice(len(car.spots), size=n, replace=False):
                st = self._take_parked()
                if st is None:
                    return
                s = car.spots[int(k)]
                pos = (s.x, s.y)
                door = self._nearest_door(c, pos)
                if self.rng.random() < oc["alight_share"]:
                    dest = self._draw_up_dest(oc["exit_share"])
                    up_route, up_radii = self._up_route(dest)
                    route = [door.threshold, door.approach] + up_route
                    radii = [cfg["door_radius"], r] + up_radii
                    self._activate(st, "up", pos, route, radii)
                    st.dest, st.car, st.onboard = dest, c, "alight"
                    self._settle(st, pos)
                    st.pref_car = c          # its car, kept while it walks out
                    self._alight_queue.append(
                        (self._open_step + int(self.rng.integers(0, n_steps)), st.aid))
                    self.counts["onboard_alight"] += 1
                else:
                    self._activate(st, "stay", pos, [pos], [r])
                    st.car, st.door_obj, st.door, st.onboard = c, door, door.index, "stay"
                    self._reserve_spot(st, int(k))
                    self._settle(st, pos)
                    self.counts["onboard_stay"] += 1
        self._alight_queue.sort()

    def _start_alighting(self):
        for landing, queue in ((self.platform, self._alight_queue),
                               (self.elevator_landing, self._elev_queue)):
            if not landing.alighting_allowed:
                continue
            while queue and queue[0][0] <= self.step_count:
                _, aid = queue.pop(0)
                st = self.agents[aid]
                if st.status != SETTLED:
                    continue
                st.status, st.idx, st.car = WALKING, 0, -1
                self._set_goal(aid, st.route[0])
                self._enter_zone(st, self._pos(aid), force=True)

    # ------------------------------------------------- destinations and routes
    def _draw_up_dest(self, exit_share: float) -> str:
        if self.rng.random() < self.cfg["elevator_share"]:
            return "elevator"
        return "exit" if self.rng.random() < exit_share else "transfer"

    def _up_route(self, dest: str):
        L, r = self.layout, self.cfg["waypoint_radius"]
        route = list({"exit": L.exit_path, "transfer": L.up_transfer_path,
                      "elevator": L.elevator_up_path}[dest])
        radii = [r] * len(route)
        if dest == "elevator":
            radii[-1] = self.cfg["door_radius"]
        return route, radii

    # ----------------------------------------------------------------- guards
    def _place_guards(self):
        """The guards stand at their points for the whole episode (static agents)."""
        self.guard_ids = []
        rad = float(self.cfg["guard_radius"])
        for g in self.layout.guards:
            st = self._take_parked()
            if st is None:
                return
            st.kind, st.status, st.behaviour, st.radius = "guard", SETTLED, "guard", rad
            self.sim.set_agent_radius(st.aid, rad)
            self.sim.set_agent_position(st.aid, Vector2(*g))
            self.sim.set_agent_velocity(st.aid, Vector2(0.0, 0.0))
            self.sim.set_agent_max_speed(st.aid, 0.0)
            self._set_goal(st.aid, g)
            self.guard_ids.append(st.aid)

    def _reach_guard(self, st: AgentState, p: Point):
        lo, hi = self.cfg["guard_time"]
        st.consult_until = self.step_count + max(1, int(round(self.rng.uniform(lo, hi) / self.dt)))
        self.sim.set_agent_max_speed(st.aid, 0.0)
        self.sim.set_agent_velocity(st.aid, Vector2(0.0, 0.0))
        self._set_goal(st.aid, p)
        self.counts["guard_visits"] += 1

    def _leave_guard(self, st: AgentState, p: Point):
        """After asking the guard, leave the platform like an ``up`` agent."""
        st.consult_until = -1
        st.dest = self._draw_up_dest(self.cfg["up_exit_share"])
        st.kind = "up"
        st.route, st.radii = self._up_route(st.dest)
        st.idx, st.stall_steps = 0, 0
        self._set_goal(st.aid, st.route[0])
        self._enter_zone(st, p, force=True)
        self.counts["guard_left"] += 1

    def guard_positions(self) -> Dict[int, Point]:
        return {aid: self._pos(aid) for aid in self.guard_ids}

    def _shuffle_one(self):
        """Draw one settled staying passenger (more likely near a door) and move it
        to a free spot close by, with probability ``away_prob`` one farther from the doors."""
        oc = self.onboard_cfg
        cand = [st for st in self.agents if st.onboard == "stay" and st.status == SETTLED]
        if not cand:
            return
        pos = [self._pos(st.aid) for st in cand]
        dd = np.array([self._door_dist(st, p) for st, p in zip(cand, pos)])
        w = np.exp(-dd / float(oc["door_scale"]))
        i = int(self.rng.choice(len(cand), p=w / w.sum()))
        st, p, d0 = cand[i], pos[i], dd[i]
        car = self.layout.cars[st.car]
        owners = self.spot_owner[st.car]
        free = [k for k, s in enumerate(car.spots)
                if not s.door_zone and owners[k] == -1
                and math.hypot(s.x - p[0], s.y - p[1]) <= oc["shuffle_radius"]]
        if not free:
            return
        if self.rng.random() < oc["away_prob"]:
            far = [k for k in free
                   if self._door_dist(st, (car.spots[k].x, car.spots[k].y)) > d0]
            free = far or free
        k = free[int(self.rng.integers(len(free)))]
        self._reserve_spot(st, k)
        st.status, st.stall_steps, st.replans = INSIDE, 0, 0
        self._enter_zone(st, p, force=True)
        self.counts["onboard_moves"] += 1

    # ------------------------------------------------------------ train cycle
    def _landing_of(self, st: AgentState) -> Optional[Landing]:
        """Waiting area where the agent boards, if it boards anything."""
        if st.dest == "elevator":
            return self.elevator_landing
        if st.kind in ("down", "robot") and st.dest != "guard":
            return self.platform
        return None

    def _committed(self, st: AgentState, landing: Optional[Landing] = None) -> bool:
        """Boarder already heading for its door's threshold."""
        landing = landing or self.platform
        if (st.status != WALKING or self._landing_of(st) is not landing
                or st.idx != len(st.route) - 1):
            return False
        return landing is self.elevator_landing or st.door_obj is not None

    def _wait_landing(self, st: AgentState) -> Optional[Landing]:
        """Landing whose doors the agent waits for while at its approach waypoint."""
        if st.status != WALKING or st.idx != len(st.route) - 2:
            return None
        landing = self._landing_of(st)
        if landing is self.platform and st.door_obj is None:
            return None
        return landing

    def _must_wait(self, landing: Landing) -> bool:
        if not landing.boarding_allowed:
            return True
        return (landing is self.elevator_landing
                and self._cabin_n >= int(self.elevator.cfg["capacity"]))

    def _doors_clear(self, landing: Optional[Landing] = None) -> bool:
        """No one in a door: no committed boarder and no moving agent near a
        threshold other than those waiting at the approach point."""
        landing = landing or self.platform
        r = float(landing.vehicle.cfg["door_clear_radius"])
        for st in self.agents:
            if st.status not in (WALKING, INSIDE):
                continue
            if self._committed(st, landing):
                return False
            if st.status == WALKING and self._landing_of(st) is landing:
                continue                    # waiting at the approach point
            if landing.near_threshold(self._pos(st.aid), r):
                return False
        return True

    def enforce_closed_doors(self):
        """Closed doors are a wall (call after each RVO2 step). The door gaps are
        static openings in the obstacle set, so anyone on the waiting side who
        has crossed the wall line while the doors are shut (or with no vehicle)
        is put back on it, with the velocity across it removed. On the platform
        the line is the yellow line's edge: nobody stands on it."""
        self._clamp(self.platform, "alight", "edge_clamps")
        self._clamp(self.elevator_landing, "elev_alight", "elevator_clamps")

    def _clamp(self, landing: Landing, exempt: str, counter: str):
        if not landing.vehicle.enabled or landing.doors_open:
            return
        x0, y0, x1, y1 = landing.bounds
        cab_top = max(c.interior[3] for c in landing.cars)
        side, wall = landing.side, landing.wall_y
        for st in self.agents:
            if st.status != WALKING or (st.onboard == exempt and st.idx == 0):
                continue                    # still on board, waiting for the doors
            p = self._pos(st.aid)
            if side < 0 and not (x0 - 0.3 <= p[0] <= x1 + 0.3 and wall - 1.0 <= p[1] <= cab_top):
                continue
            lim = wall + side * st.radius
            if (p[1] >= lim) if side > 0 else (p[1] <= lim):
                continue
            v = self.sim.get_agent_velocity(st.aid)
            vy = max(0.0, v.y()) if side > 0 else min(0.0, v.y())
            self.sim.set_agent_position(st.aid, Vector2(p[0], lim))
            self.sim.set_agent_velocity(st.aid, Vector2(v.x(), vy))
            self.counts[counter] += 1

    def _clear_doorways(self, landing: Optional[Landing] = None):
        """While the doors close, a boarder stalled at or in a doorway for
        ``door_stall_time`` backs out and waits for the next vehicle."""
        landing = landing or self.platform
        r = float(landing.vehicle.cfg["door_clear_radius"])
        limit = self.cfg["door_stall_time"]
        for st in self.agents:
            if st.status not in (WALKING, INSIDE) or self._landing_of(st) is not landing:
                continue
            p = self._pos(st.aid)
            if st.status == INSIDE:
                near = landing.near_threshold(p, r)
            else:
                near = self._committed(st, landing) and not landing.in_vehicle(p)
            if not near or self._vel(st.aid) >= self.cfg["stall_speed"]:
                st.doorway_steps = 0
                continue
            st.doorway_steps += 1
            if st.doorway_steps * self.dt >= limit:
                self._back_out(st)

    def _close_doors(self, forced: bool):
        """Doors close: alighting passengers who have not reached their door stay
        on board; after ``max_hold`` (*forced*), boarders still outside go back to
        wait at the approach point."""
        self.counts["forced_close"] += int(forced)
        for st in self.agents:
            if st.status != WALKING:
                continue
            p = self._pos(st.aid)
            if st.onboard == "alight" and st.idx == 0:
                self.counts["rode_on"] += 1
                st.kind, st.onboard, st.car = "stay", "stay", st.pref_car
                st.door_obj = self._nearest_door(st.car, p)
                st.door = st.door_obj.index
                self._reserve_spot(st, self._nearest_free_spot(st, p))
                self._settle(st, p)
            elif forced and self._committed(st) and self.layout.car_containing(*p) < 0:
                st.idx -= 1
                self._set_goal(st.aid, st.route[st.idx])

    def _back_out(self, st: AgentState):
        """Boarder returns to wait at its door's approach point."""
        self._release_spot(st)
        if st.dest == "elevator":
            st.car, st.door_obj = -1, None
        st.status, st.idx, st.target = WALKING, len(st.route) - 2, None
        st.stall_steps = st.doorway_steps = st.replans = 0
        self._set_goal(st.aid, st.route[st.idx])
        self.counts["backed_out"] += 1

    def _depart(self):
        """Every agent inside a car leaves with the train; a boarder caught in a
        doorway goes back to wait on the platform."""
        for st in self.agents:
            if st.status == PARKED:
                continue
            c = self.layout.car_containing(*self._pos(st.aid))
            if c < 0 and st.onboard == "stay":
                c = st.car                  # on board, caught in a doorway while moving
            if c < 0:
                if st.kind in ("down", "robot") and (st.status == INSIDE or self._committed(st)):
                    self._back_out(st)
                continue
            if st.kind in ("down", "robot"):
                self.boarded_per_car[c] += 1
            if st.aid == self.robot_id:
                self.robot_departed = True
            self.counts["departed"] += 1
            self._park(st)

    # --------------------------------------------------------- elevator cycle
    def _on_elevator_arrival(self):
        """The elevator has stopped: it brings a few passengers, who all get off
        once its doors open and walk to the train."""
        ec, cfg = self.elevator.cfg, self.cfg
        self.counts["elevator_trips"] += 1
        open_step = self.step_count + int(round(float(ec["hold_closed"]) / self.dt))
        n_steps = max(1, int(round(float(ec["alight_window"]) / self.dt)))
        lo, hi = ec["arrivals"]
        cab = self.layout.elevator
        n = min(len(cab.spots), int(self.rng.integers(int(lo), int(hi) + 1)))
        r = cfg["waypoint_radius"]
        for k in self.rng.choice(len(cab.spots), size=n, replace=False):
            st = self._take_parked()
            if st is None:
                break
            s = cab.spots[int(k)]
            pos = (s.x, s.y)
            route = list(self.layout.elevator_out_path)
            radii = [cfg["door_radius"]] + [r] * (len(route) - 1)
            self._activate(st, "down", pos, route, radii)
            st.onboard = "elev_alight"
            st.pref_car = self._draw_car()
            self._settle(st, pos)
            self._elev_queue.append((open_step + int(self.rng.integers(0, n_steps)), st.aid))
            self.counts["elevator_arrivals"] += 1
        self._elev_queue.sort()

    def _elevator_closed(self, forced: bool):
        landing = self.elevator_landing
        if not forced:
            return
        for st in self.agents:
            if self._committed(st, landing) and not landing.in_vehicle(self._pos(st.aid)):
                st.idx -= 1
                self._set_goal(st.aid, st.route[st.idx])

    def _elevator_depart(self):
        """Everyone in the cabin leaves with it; a rider caught in the door waits."""
        landing = self.elevator_landing
        for st in self.agents:
            if st.status == PARKED or st.kind == "guard" or st.aid == self.robot_id:
                continue
            p = self._pos(st.aid)
            if landing.in_vehicle(p):
                if st.dest == "elevator":
                    self.counts["retired_elevator"] += 1
                elif st.onboard == "elev_alight":
                    self.counts["elevator_rode_on"] += 1
                self._park(st)
            elif self._landing_of(st) is landing and (st.status == INSIDE
                                                      or self._committed(st, landing)):
                self._back_out(st)

    def _make_way(self, landing: Landing):
        """While people alight, those waiting near a door step aside, one at a time."""
        if landing.state != LET_OUT:
            landing.credit = 0.0
            return
        landing.credit += self.rng.poisson(self.make_way_cfg["rate"] * len(landing.doors) * self.dt)
        while landing.credit >= 1:
            landing.credit -= 1
            self._make_way_one(landing)

    def _make_way_one(self, landing: Landing):
        mw = self.make_way_cfg
        cand, w = [], []
        for st in self.agents:
            if not st.holding or st.aside_moving or self._wait_landing(st) is not landing:
                continue
            p = self._pos(st.aid)
            d = landing.nearest_door(p)
            if math.hypot(d.approach[0] - p[0], d.approach[1] - p[1]) > mw["radius"]:
                continue
            dx = p[0] - d.x
            if abs(dx) > d.width / 2.0 + mw["side_clear"]:
                continue                    # already beside the door
            cand.append((st, p, d, dx))
            w.append(math.exp(-abs(dx) / mw["door_scale"]))
        if not cand:
            return
        w = np.asarray(w)
        st, p, d, dx = cand[int(self.rng.choice(len(cand), p=w / w.sum()))]
        side = (1.0 if dx > 0 else -1.0) if abs(dx) > 0.05 else float(self.rng.choice([-1.0, 1.0]))
        x = d.x + side * (d.width / 2.0 + mw["side_clear"] + self.rng.uniform(0.0, mw["side_spread"]))
        bx0, by0, bx1, by1 = landing.bounds
        x = float(np.clip(x, bx0 + st.radius + 0.05, bx1 - st.radius - 0.05))
        y = landing.waiting_side(p[1], st.radius + 0.05)
        y = float(np.clip(y, by0 + st.radius, by1 - st.radius))
        st.anchor, st.aside_moving = (x, y), True
        self._set_goal(st.aid, st.anchor)
        self.counts["make_way_moves"] += 1

    def _take_parked(self) -> Optional[AgentState]:
        for st in self.agents:
            if st.aid != self.robot_id and st.status == PARKED:
                return st
        self.counts["pool_exhausted"] += 1
        return None

    # ------------------------------------------------------------ per step
    def _enter_zone(self, st: AgentState, p: Point, force: bool = False):
        """Apply the zone's ORCA tolerance and speed cap when the agent changes zone."""
        z = self.zone_map.classify(*p)
        if z == st.zone and not force:
            return
        st.zone = z
        zp = self.zone_params.get(z, NEUTRAL)
        if not self._train_here:
            zp = self.no_train_params.get(z, zp)
        prof = zp.apply(st.base, self.floors)
        st.applied = prof
        self.sim.set_agent_time_horizon(st.aid, prof.time_horizon)
        self.sim.set_agent_time_horizon_obst(st.aid, prof.time_horizon_obst)
        self.sim.set_agent_neighbor_dist(st.aid, prof.neighbor_dist)
        v = min(st.speed, st.stair_speed) if zp.stair else st.speed
        if st.holding:
            v = min(v, self.cfg["hold_speed"])
        self.sim.set_agent_max_speed(st.aid, v)
        self._on_zone_change(st, z)

    def _on_zone_change(self, st: AgentState, z: str):
        if (st.kind in ("down", "robot") and z == "platform" and st.door_obj is None
                and st.dest != "guard"):
            self._choose_door_on_platform(st, self._pos(st.aid))

    # ------------------------------------------------------- standing spots
    def _release_spot(self, st: AgentState):
        if st.spot >= 0 and st.car >= 0 and self.spot_owner[st.car][st.spot] == st.aid:
            self.spot_owner[st.car][st.spot] = -1
        st.spot = -1

    def _reserve_spot(self, st: AgentState, k: int):
        self._release_spot(st)
        if k >= 0:
            self.spot_owner[st.car][k] = st.aid
            st.spot = k
            s = self._cars[st.car].spots[k]
            st.target = (s.x, s.y)
            self._set_goal(st.aid, st.target)

    def _choose_spot(self, st: AgentState, door: Door, exclude=()) -> int:
        """Free, reservable spot of the agent's car with the lowest cost: close to
        the door along the car, deep (far from the door-side wall), plus noise."""
        cfg = self.cfg
        car = self._cars[st.car]
        owners = self.spot_owner[st.car]
        best, best_c = -1, math.inf
        for k, s in enumerate(car.spots):
            if s.door_zone or owners[k] != -1 or k in exclude:
                continue
            c = (abs(s.x - door.x) - cfg["spot_depth_weight"] * s.depth
                 + self.rng.normal(0.0, cfg["spot_noise"]))
            if c < best_c:
                best, best_c = k, c
        return best

    def _nearest_free_spot(self, st: AgentState, p: Point) -> int:
        car = self._cars[st.car]
        owners = self.spot_owner[st.car]
        best, best_d = -1, self.cfg["occupied_radius"]
        for k, s in enumerate(car.spots):
            if s.door_zone or owners[k] != -1:
                continue
            d = math.hypot(s.x - p[0], s.y - p[1])
            if d < best_d:
                best, best_d = k, d
        return best

    def _settle(self, st: AgentState, p: Point):
        st.status = SETTLED
        self.sim.set_agent_max_speed(st.aid, 0.0)
        self.sim.set_agent_velocity(st.aid, Vector2(0.0, 0.0))
        self._set_goal(st.aid, p)

    def _update_walking(self, st: AgentState, p: Point):
        if st.consult_until >= 0:
            if self.step_count >= st.consult_until:
                self._leave_guard(st, p)
            return
        goal = st.route[st.idx]
        d = math.hypot(goal[0] - p[0], goal[1] - p[1])
        passed = False
        if st.idx + 1 < len(st.route):
            nxt = st.route[st.idx + 1]
            passed = (math.hypot(nxt[0] - p[0], nxt[1] - p[1])
                      < math.hypot(nxt[0] - goal[0], nxt[1] - goal[1]))
        landing = self._wait_landing(st)
        waiting = landing is not None and self._must_wait(landing)
        if waiting:
            # Stand still near the door (a waiting crowd does not press into the
            # doorway); one that has ended up in a doorway or a car walks back out.
            cfg = self.cfg
            r = float(landing.vehicle.cfg["door_clear_radius"])
            if landing.in_vehicle(p) or landing.near_threshold(p, r):
                self._release_hold(st, goal, p)
            elif st.holding and st.aside_moving:
                # Stepping aside to its place beside the door (make way).
                da = math.hypot(st.anchor[0] - p[0], st.anchor[1] - p[1])
                if da < 0.25:
                    st.aside_moving = False
                self.sim.set_agent_max_speed(
                    st.aid, min(self.make_way_cfg["speed"], max(0.05, 0.5 * da / self.dt)))
            elif st.holding:
                # Pushed aside: take the new place instead of springing back.
                da = math.hypot(st.anchor[0] - p[0], st.anchor[1] - p[1])
                if da > cfg["hold_slack"]:
                    st.anchor, da = p, 0.0
                    self._set_goal(st.aid, p)
                # The wrapper's preferred velocity is always at max speed towards
                # the goal; cap the speed by the distance so it settles on its spot
                # instead of overshooting it every step.
                self.sim.set_agent_max_speed(st.aid, min(cfg["hold_speed"], 0.5 * da / self.dt))
            else:
                st.stall_steps = st.stall_steps + 1 if self._vel(st.aid) < cfg["stall_speed"] else 0
                queued = (d < cfg["wait_radius"] + cfg["queue_extra"]
                          and st.stall_steps * self.dt >= cfg["queue_stall_time"])
                if d < cfg["wait_radius"] or queued:
                    a = (p[0], landing.waiting_side(p[1], st.radius))
                    st.holding, st.anchor, st.stall_steps = True, a, 0
                    self._set_goal(st.aid, a)
                    self.sim.set_agent_max_speed(st.aid, min(st.speed, cfg["hold_speed"]))
            if not st.holding:
                self._reconsider_door(st, p)
            return
        if st.holding:
            self._release_hold(st, goal, p)
        if (d < st.radii[st.idx] or passed) and not waiting:
            st.idx += 1
            if st.idx >= len(st.route) and st.dest == "guard":
                self._reach_guard(st, p)
                return
            if (st.idx >= len(st.route) and st.kind in ("down", "robot")
                    and st.door_obj is None):
                self._choose_door_on_platform(st, p)    # fallback at platform_entry
            if st.idx >= len(st.route) and st.dest == "elevator":
                # Into the elevator cabin: take a spot there.
                st.status, st.target, st.stall_steps = INSIDE, None, 0
                st.car, st.door_obj = self.cabin_idx, self.layout.elevator.doors[0]
                self._reserve_spot(st, self._choose_spot(st, st.door_obj))
                if st.spot < 0:
                    self._set_goal(st.aid, self.layout.elevator.centre)
            elif st.idx >= len(st.route):
                if st.kind == "up":
                    self.counts["retired_" + st.dest] += 1
                    self._park(st)
                    return
                st.status = INSIDE
                st.target = None
                st.stall_steps = 0
                self._reserve_spot(st, self._choose_spot(st, st.door_obj))
                if st.spot < 0:      # car full: walk in and settle where it stalls
                    self._set_goal(st.aid, self._cars[st.car].centre)
            else:
                self._set_goal(st.aid, st.route[st.idx])
        if st.status == INSIDE:
            self._update_inside(st, p)
        elif st.status == WALKING:
            self._reconsider_door(st, p)

    def _release_hold(self, st: AgentState, goal: Point, p: Point):
        if not st.holding:
            return
        st.holding, st.anchor, st.stall_steps = False, None, 0
        st.aside_moving = False
        self._set_goal(st.aid, goal)
        self._enter_zone(st, p, force=True)     # restores the zone's speed cap

    def _draw_spawn_time(self) -> Tuple[float, Optional[float]]:
        """Robot entry time after reset, and the seconds from it to the next train.

        With ``spawn_time: random`` the wait for the next train is uniform between
        0 (a train arriving as the robot enters) and the nominal gap between a
        departure and the next arrival (a train that has just left). The first
        train arrives ``first_arrival`` s after reset, so one has always called
        before the robot enters.
        """
        st = self.robot_cfg["spawn_time"]
        if st != "random":
            return float(st), None
        tc = self.train.cfg
        if not self.train.enabled:
            return 0.0, None
        busy = sum(float(tc[k]) for k in ("hold_closed", "alight_only", "open_time",
                                         "closed_before_depart", "move_time"))
        gap = max(0.0, float(tc["headway"]) - busy)
        wait = float(self.rng.uniform(0.0, gap))
        return float(tc["first_arrival"]) + float(tc["headway"]) - wait, wait

    def _boarding_now(self) -> bool:
        return self.platform.boarding_allowed

    def _update_zone_state(self):
        """Platform zones follow the train: switch parameters when boarding opens or ends."""
        here = self._boarding_now()
        if here == self._train_here:
            return
        self._train_here = here
        for st in self.agents:
            if st.status == WALKING and st.zone in self.no_train_params:
                self._enter_zone(st, self._pos(st.aid), force=True)

    def _update_inside(self, st: AgentState, p: Point):
        cfg = self.cfg
        if st.target is not None and math.hypot(st.target[0] - p[0], st.target[1] - p[1]) \
                < cfg["inside_target_radius"]:
            self._settle(st, p)
            return
        car = self._cars[st.car]
        x0, y0, x1, y1 = car.interior
        inside_car = x0 <= p[0] <= x1 and y0 <= p[1] <= y1
        if inside_car and self._vel(st.aid) < cfg["stall_speed"]:
            st.stall_steps += 1
        else:
            st.stall_steps = 0
        if not inside_car:
            return
        stalled = st.stall_steps * self.dt
        if not car.in_door_zone(*p):
            if stalled >= cfg["stall_time"]:
                # Stay here; hold the free spot underneath, if any, so nobody else picks it.
                self._reserve_spot(st, self._nearest_free_spot(st, p))
                self._settle(st, p)
        elif stalled >= cfg["door_stall_time"]:
            if st.replans >= cfg["max_replans"]:
                self._release_spot(st)
                self._settle(st, p)
                self.counts["door_zone_settles"] += 1
                return
            old = st.spot
            k = self._choose_spot(st, st.door_obj, exclude={old})
            if k >= 0:
                self._reserve_spot(st, k)
            st.replans += 1
            self.counts["door_replans"] += 1
            st.stall_steps = 0

    def update(self):
        """Advance the crowd logic by one step (call before the RVO2 step)."""
        tr = self.train
        if tr.enabled:
            clear = True
            if tr.state == CLOSING:
                self._clear_doorways()
                clear = self._doors_clear()
                self.counts["hold_s"] += self.dt
            entered = tr.step(clear)
            if entered == CLOSED:
                self._close_doors(forced=not clear)
            elif entered == DEPARTING:
                self._depart()
            elif entered == ARRIVED:
                self._on_arrival()
        ev = self.elevator
        if ev.enabled:
            clear = True
            if ev.state == CLOSING:
                self._clear_doorways(self.elevator_landing)
                clear = self._doors_clear(self.elevator_landing)
            entered = ev.step(clear)
            if entered == CLOSED:
                self._elevator_closed(forced=not clear)
            elif entered == DEPARTING:
                self._elevator_depart()
            elif entered == ARRIVED:
                self._on_elevator_arrival()
        self._update_zone_state()
        t = self.step_count * self.dt
        if not self.robot_spawned and t >= self.robot_spawn_t:
            self._spawn_robot()
        self.down_credit += self.rng.poisson(self.cfg["down_rate"] * self.dt)
        self.up_credit += self.rng.poisson(self.cfg["up_rate"] * self.dt)
        while self.down_credit >= 1 and self._spawn_down():
            self.down_credit -= 1
        while self.up_credit >= 1 and self._spawn_up():
            self.up_credit -= 1
        self._start_alighting()
        since_open = (self.step_count - self._open_step) * self.dt
        if (tr.present and 0 <= since_open < float(self.onboard_cfg["shuffle_time"])
                and float(self.onboard_cfg["fill"]) > 0):
            self._shuffle_credit += self.rng.poisson(
                float(self.onboard_cfg["shuffle_rate"]) * len(self.layout.cars) * self.dt)
            while self._shuffle_credit >= 1:
                self._shuffle_credit -= 1
                self._shuffle_one()
        self._measure_doors()
        self._make_way(self.platform)
        self._make_way(self.elevator_landing)
        for st in self.agents:
            if st.status not in (WALKING, INSIDE):
                continue
            p = self._pos(st.aid)
            self._enter_zone(st, p)
            if st.status == WALKING:
                self._update_walking(st, p)
            else:
                self._update_inside(st, p)
        self.step_count += 1

    # --------------------------------------------------------------- queries
    def active_ids(self) -> List[int]:
        return [st.aid for st in self.agents if st.status != PARKED and st.kind != "guard"]

    def inactive_ids(self) -> List[int]:
        return [st.aid for st in self.agents if st.status == PARKED]

    def robot_settled(self) -> bool:
        return self.robot_departed or self.agents[self.robot_id].status == SETTLED

    def robot_progress(self) -> float:
        """Fraction of the robot's route already covered (0 before it spawns, 1 once settled)."""
        if self.robot_settled():
            return 1.0
        st = self.agents[self.robot_id]
        if st.status == PARKED or not st.route:
            return 0.0
        return min(1.0, st.idx / len(st.route))

    def summary(self) -> dict:
        per_car = [0] * len(self.layout.cars)
        for st in self.agents:
            if (st.status == SETTLED and 0 <= st.car < self.cabin_idx and not st.onboard
                    and st.kind != "guard"):
                per_car[st.car] += 1
        return {
            "active": sum(1 for st in self.agents if st.status != PARKED and st.kind != "guard"),
            "walking": sum(1 for st in self.agents if st.status == WALKING),
            "inside": sum(1 for st in self.agents if st.status == INSIDE),
            "settled_per_car": per_car,
            "boarded_per_car": [b + n for b, n in zip(self.boarded_per_car, per_car)],
            "train_state": self.train.state,
            "platform_state": self.platform.state,
            "elevator_state": self.elevator.state,
            "elevator_landing_state": self.elevator_landing.state,
            "next_train_at_entry": self.next_train_at_entry,
            **self.counts,
            "retired_up": (self.counts["retired_exit"] + self.counts["retired_transfer"]
                           + self.counts["retired_elevator"]),
        }

    def appearance(self) -> Tuple[Dict[int, str], Dict[int, float]]:
        beh = {st.aid: st.behaviour for st in self.agents}
        rad = {st.aid: st.radius for st in self.agents}
        return beh, rad
