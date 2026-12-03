"""State of a waiting area in front of a vehicle: the platform (train) or the
elevator entry (elevator).

The state is derived from the vehicle's cycle (``train.py``):

* ``empty``    — no vehicle;
* ``closed``   — vehicle stopped, doors closed;
* ``let_out``  — doors open for alighting only; people waiting near a door
  step aside, one at a time (``CrowdManager._make_way``);
* ``boarding`` — alighting and boarding;
* ``closing``  — doors about to close once clear.

A disabled vehicle keeps its doors open: the landing is always ``boarding``.
The class holds geometry and state only; moving agents is the crowd's job.
"""

from __future__ import annotations

import math
from typing import List, Tuple

from orca_rl.environments.metro.layout import Car, Door
from orca_rl.environments.metro.train import ALIGHT_ONLY, ARRIVED, CLOSED as V_CLOSED
from orca_rl.environments.metro.train import CLOSING as V_CLOSING
from orca_rl.environments.metro.train import OPEN, Train

EMPTY, CLOSED, LET_OUT, BOARDING, CLOSING = "empty", "closed", "let_out", "boarding", "closing"

Point = Tuple[float, float]
Rect = Tuple[float, float, float, float]


class Landing:
    def __init__(self, name: str, vehicle: Train, cars: List[Car], bounds: Rect,
                 wall_y: float, side: int):
        """*cars*: the vehicle's compartments (train cars, or the elevator cabin);
        *bounds*: x0, y0, x1, y1 of the waiting area; *wall_y*: y of the line
        people must not cross while the doors are shut; *side*: +1 if the waiting
        area lies above that line (platform), -1 if below (elevator entry)."""
        self.name = name
        self.vehicle = vehicle
        self.cars = cars
        self.doors: List[Door] = [d for c in cars for d in c.doors]
        self.bounds = bounds
        self.wall_y = wall_y
        self.side = side
        self.credit = 0.0          # make-way draws owed (Poisson credit)

    @property
    def state(self) -> str:
        v = self.vehicle
        if not v.enabled:
            return BOARDING
        s = v.state
        if s == ALIGHT_ONLY:
            return LET_OUT
        if s == OPEN:
            return BOARDING
        if s == V_CLOSING:
            return CLOSING
        if s in (ARRIVED, V_CLOSED):
            return CLOSED
        return EMPTY

    @property
    def boarding_allowed(self) -> bool:
        return self.state == BOARDING

    @property
    def alighting_allowed(self) -> bool:
        return self.state in (LET_OUT, BOARDING, CLOSING)

    @property
    def doors_open(self) -> bool:
        return self.alighting_allowed

    def in_vehicle(self, p: Point) -> bool:
        for c in self.cars:
            x0, y0, x1, y1 = c.interior
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                return True
        return False

    def near_threshold(self, p: Point, r: float) -> bool:
        return any(math.hypot(d.threshold[0] - p[0], d.threshold[1] - p[1]) < r for d in self.doors)

    def nearest_door(self, p: Point) -> Door:
        return min(self.doors, key=lambda d: math.hypot(d.approach[0] - p[0], d.approach[1] - p[1]))

    def waiting_side(self, y: float, r: float) -> float:
        """*y* pushed to the waiting side of the wall line, *r* clear of it."""
        lim = self.wall_y + self.side * r
        return max(y, lim) if self.side > 0 else min(y, lim)
