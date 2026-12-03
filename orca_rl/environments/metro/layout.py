"""Parametric geometry of the metro-station scenario (top view, metres).

Everything is generated from the ``metro.geometry`` block of the world YAML:

* a side platform walled on the left, right and top; the top wall has three
  openings: the fan in front of the second car, the elevator entry in front of
  the third and the exit corridor near the right end;
* a yellow safety line along the platform edge, solid (an obstacle) except in
  front of each door;
* a fan, a flat trapezoid as long as a car at the platform and as wide as the
  staircase at its top, through which the staircase reaches the platform;
* an elevator in front of the third car, at the end of a short entry corridor;
  its cabin is a ``Car`` kept apart from the train (``MetroLayout.elevator``);
* two security guards at fixed points by the platform's back wall;
* an L-shaped staircase: a flight perpendicular to the platform, a flat
  landing, and a flight parallel to the platform running to the right. A thin
  physical barrier splits it into a down lane and an up lane along both
  flights and the landing; each lane keeps its side through the turn (north =
  down, south = up on the parallel flight);
* an upper hall, square, whose corners on the staircase side are rounded. The
  barrier continues through it as a thin division: people going down enter the
  north half through its open east side; the south half is closed except for a
  short transfer stair in its south wall, where people changing platform leave;
* an exit corridor perpendicular to the platform at its right end;
* a stationary train of ``n_cars`` cars at the bottom, whose platform-side
  wall has one gap per door. Each car interior carries a grid of standing spots.

Physical obstacles (sent to RVO2) are returned as counter-clockwise polygons.
Decorations are drawing-only primitives (plain dicts, JSON-serialisable) that
the renderer paints under the obstacles; agents never collide with them.
Named zones (axis-aligned rectangles, see ``ZONE_PRIORITY``) let the crowd
change behaviour by area.

The whole layout is translated so that its bounding box is centred on the
origin, because the renderer always draws world (0, 0) at the window centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

Point = Tuple[float, float]
Polygon = List[Point]
Rect = Tuple[float, float, float, float]


DEFAULT_GEOMETRY = {
    # Train (Santiago Metro NS-93 / NS-16 reference)
    "n_cars": 4,
    "car_length": 15.0,
    "car_width": 2.6,
    "car_wall": 0.15,
    "car_gap": 0.6,
    "doors_per_car": 4,
    "door_width": 1.3,
    "train_platform_gap": 0.1,
    # Platform
    "platform_length": 66.0,
    "platform_width": 4.5,
    "station_wall": 0.3,
    # Exit corridor, perpendicular to the platform at its right end
    "exit_width": 2.5,
    "exit_length": 6.0,
    "exit_offset": 3.0,          # platform right end to the corridor's east side
    # L-shaped staircase
    "stair_width": 3.6,
    "stair_tread": 0.28,         # drawing only
    "stair_wall": 0.2,
    "stair_offset_x": 23.4,      # platform x of the perpendicular flight's west side (car 2)
    "flight1_length": 6.0,       # perpendicular flight (platform -> landing)
    "flight2_length": 20.0,      # parallel flight (landing -> hall)
    "barrier_width": 0.08,       # handrail between the down and up lanes
    # Upper hall and transfer stair
    "room_size": 8.0,
    "transfer_width": 2.5,
    "transfer_length": 3.0,
    "fillet_segments": 8,
    # Zones and car interior
    "door_front_depth": 1.5,
    "door_front_margin": 0.5,
    "spot_spacing": 0.6,
    "spot_inset": 0.35,
    # Track bed drawn below the train
    "track_margin": 0.5,
    # Fan between the staircase and the platform
    "fan_height": 2.0,
    "fan_car": 2,                # 1-based car whose length the fan's platform side spans
    # Yellow safety line (an obstacle, open in front of each door)
    "yellow_width": 0.4,
    "yellow_gap_margin": 0.15,   # beyond each side of a door
    # Elevator
    "elevator_car": 3,           # 1-based car it faces
    "elevator_entry_width": 3.0,
    "elevator_entry_length": 3.0,
    "elevator_cabin_width": 2.2,
    "elevator_cabin_depth": 2.2,
    "elevator_door_width": 1.1,
    # Security guards: platform x and y (local frame: platform edge y = 0)
    "guards": [[10.0, 3.9], [54.0, 3.9]],
    "guard_attend": 0.9,         # m from a guard towards the train: where people stand to ask
}

# Zone names in priority order: the first one containing a point wins.
ZONE_PRIORITY = ("car", "elevator", "door_front", "elevator_hall", "platform", "stair",
                 "landing", "corridor", "room")


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    """Axis-aligned rectangle, counter-clockwise."""
    xa, xb = min(x0, x1), max(x0, x1)
    ya, yb = min(y0, y1), max(y0, y1)
    return [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]


def signed_area(poly: Polygon) -> float:
    s = 0.0
    for i, (x0, y0) in enumerate(poly):
        x1, y1 = poly[(i + 1) % len(poly)]
        s += x0 * y1 - x1 * y0
    return s / 2.0


def _seg_wall(p0: Point, p1: Point, t: float, side: int = +1) -> Polygon:
    """Thin quadrilateral wall of thickness t along the segment p0→p1, on its
    left (side=+1) or right (side=-1). Each end is extended by t/2 along the
    segment so consecutive pieces overlap and leave no gap. Counter-clockwise."""
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy * side, ux * side
    e = t / 2.0
    a = (x0 - ux * e, y0 - uy * e)
    b = (x1 + ux * e, y1 + uy * e)
    c = (b[0] + nx * t, b[1] + ny * t)
    d = (a[0] + nx * t, a[1] + ny * t)
    poly = [a, b, c, d]
    return poly if signed_area(poly) > 0 else poly[::-1]


def _arc_points(cx: float, cy: float, r: float, a0_deg: float, a1_deg: float, n: int) -> List[Point]:
    """n+1 points on the arc of centre (cx, cy) and radius r, from a0 to a1 degrees."""
    out = []
    for k in range(n + 1):
        a = math.radians(a0_deg + (a1_deg - a0_deg) * k / n)
        out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return out


def _arc_wall(cx: float, cy: float, pts: List[Point], t: float) -> List[Polygon]:
    """Wall pieces of thickness t along an arc polyline, on the side away from the centre."""
    pieces = []
    for p0, p1 in zip(pts[:-1], pts[1:]):
        ux, uy = p1[0] - p0[0], p1[1] - p0[1]
        mx, my = (p0[0] + p1[0]) / 2.0 - cx, (p0[1] + p1[1]) / 2.0 - cy
        # Left normal of the segment is (-uy, ux); it points away from the centre
        # when its dot product with the centre->midpoint vector is positive.
        side = +1 if (-uy * mx + ux * my) > 0 else -1
        pieces.append(_seg_wall(p0, p1, t, side))
    return pieces


@dataclass
class Spot:
    x: float
    y: float
    depth: float        # distance to the door-side wall (y1 - y): 0 = by the doors
    door_zone: bool     # inside the car's door zone: never reserved


@dataclass
class Door:
    car: int                 # 0-based car index (0 = nearest the staircase)
    index: int               # 0-based door index within the car, left to right
    x: float                 # door centre
    width: float
    approach: Point          # point on the platform in front of the door
    threshold: Point         # point in the middle of the door gap
    front: Rect = (0.0, 0.0, 0.0, 0.0)   # zone in front of the door, gap included


@dataclass
class Car:
    index: int
    x0: float
    x1: float
    interior: Rect           # x0, y0, x1, y1 (free space)
    doors: List[Door] = field(default_factory=list)
    spots: List[Spot] = field(default_factory=list)
    door_side: str = "top"   # wall holding the doors: "top" (train) or "bottom" (elevator)

    @property
    def centre(self) -> Point:
        x0, y0, x1, y1 = self.interior
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    @property
    def capacity(self) -> int:
        """Number of standing spots that may be reserved (outside the door zone)."""
        return sum(1 for s in self.spots if not s.door_zone)

    def in_door_zone(self, x: float, y: float) -> bool:
        """Within 0.9 m of the door-side wall and beside a door gap."""
        x0, y0, x1, y1 = self.interior
        if (y > y0 + 0.9) if self.door_side == "bottom" else (y < y1 - 0.9):
            return False
        return any(abs(x - d.x) < d.width / 2.0 + 0.4 for d in self.doors)


@dataclass
class MetroLayout:
    geometry: Dict[str, float]
    obstacles: List[Polygon]
    decorations: List[dict]
    cars: List[Car]
    platform: Rect                       # (x0, y0, x1, y1)
    bounds: Rect
    # Paths (centre lines) as point lists, in walking order
    down_path: List[Point]               # hall entrance lane -> platform entry
    up_transfer_path: List[Point]        # platform -> up lane -> hall -> transfer stair end
    exit_path: List[Point]               # in front of the exit -> corridor end
    # Spawn / retire regions
    down_spawn: Rect                     # strip inside the hall's north half, by its open side
    robot_spawn: Point
    transfer_retire: Point
    exit_retire: Point
    # Zones: name -> list of rects (priority in ZONE_PRIORITY)
    zones: Dict[str, List[Rect]]
    lane_half_width: float
    platform_entry: Point                # where the down path reaches the platform
    elevator: Car = None                 # elevator cabin (not one of the train's cars)
    elevator_up_path: List[Point] = field(default_factory=list)    # platform -> cabin threshold
    elevator_out_path: List[Point] = field(default_factory=list)   # cabin threshold -> platform
    elevator_hall: Rect = (0.0, 0.0, 0.0, 0.0)   # entry corridor (waiting area)
    yellow_y: float = 0.0                # platform-side edge of the yellow line (world y)
    guards: List[Point] = field(default_factory=list)
    guard_attend: List[Point] = field(default_factory=list)
    offset: Point = (0.0, 0.0)           # local -> world translation

    @property
    def doors(self) -> List[Door]:
        return [d for c in self.cars for d in c.doors]

    def car_containing(self, x: float, y: float) -> int:
        """Index of the car whose interior contains (x, y), or -1."""
        for car in self.cars:
            x0, y0, x1, y1 = car.interior
            if x0 <= x <= x1 and y0 <= y <= y1:
                return car.index
        return -1


def build_layout(geometry: dict | None = None) -> MetroLayout:
    g = dict(DEFAULT_GEOMETRY)
    g.update(geometry or {})

    # ---- local frame: platform edge at y = 0, platform left end at x = 0 ----
    P_len, P_w = g["platform_length"], g["platform_width"]
    sw = g["station_wall"]
    gap = g["train_platform_gap"]
    cw, cwall = g["car_width"], g["car_wall"]
    n_cars, c_len, c_gap = int(g["n_cars"]), g["car_length"], g["car_gap"]
    train_len = n_cars * c_len + (n_cars - 1) * c_gap
    train_x0 = (P_len - train_len) / 2.0
    train_top = -gap                      # platform-side face of the train
    train_bot = train_top - cw

    W = g["stair_width"]
    stw = g["stair_wall"]
    a = g["stair_offset_x"]
    L1, L2 = g["flight1_length"], g["flight2_length"]
    S = g["room_size"]
    bw = g["barrier_width"]
    Tw, Tl = g["transfer_width"], g["transfer_length"]
    Ew, El, eo = g["exit_width"], g["exit_length"], g["exit_offset"]
    nf = int(g["fillet_segments"])
    tread = g["stair_tread"]

    yw = P_w + sw                         # outer face of the platform top wall
    ys = P_w + g["fan_height"]            # foot of flight 1 = top of the fan
    fc = int(g["fan_car"]) - 1
    fx0 = train_x0 + fc * (c_len + c_gap) # fan, platform side: the length of that car
    fx1 = fx0 + c_len
    xc = a + W / 2.0                      # axis of flight 1
    yc = ys + L1 + W / 2.0                # axis of flight 2 and of the hall
    R0, R1 = a + W + L2, a + W + L2 + S   # hall x extent
    r = (S - W) / 2.0                     # fillet radius
    Tx = R0 + S / 2.0                     # transfer stair axis
    Ex = P_len - eo - Ew / 2.0            # exit corridor axis
    y_d = (yc + yc + W / 2.0) / 2.0       # down lane on flight 2
    y_u = (yc - W / 2.0 + yc) / 2.0       # up lane on flight 2
    x_d = (a + xc) / 2.0                  # down lane on flight 1
    x_u = (xc + a + W) / 2.0              # up lane on flight 1

    flight1 = (a, ys, a + W, ys + L1)
    landing = (a, ys + L1, a + W, ys + L1 + W)
    flight2 = (a + W, ys + L1, R0, ys + L1 + W)
    fan_poly = [(fx0, P_w), (fx1, P_w), (a + W, ys), (a, ys)]

    # Elevator: entry corridor from the platform, cabin door ``entry_length`` from the platform
    ex = train_x0 + (int(g["elevator_car"]) - 1) * (c_len + c_gap) + c_len / 2.0
    EWe, ELe = g["elevator_entry_width"], g["elevator_entry_length"]
    cw_e, cd_e, dw_e = (g["elevator_cabin_width"], g["elevator_cabin_depth"],
                        g["elevator_door_width"])
    y_ed = P_w + ELe                      # platform-side face of the cabin's door wall
    hall_e = (ex - EWe / 2.0, P_w, ex + EWe / 2.0, y_ed)
    cab = (ex - cw_e / 2.0, y_ed + stw, ex + cw_e / 2.0, y_ed + stw + cd_e)
    room = (R0, yc - S / 2.0, R1, yc + S / 2.0)
    transfer = (Tx - Tw / 2.0, yc - S / 2.0 - Tl, Tx + Tw / 2.0, yc - S / 2.0)
    corridor = (Ex - Ew / 2.0, yw, Ex + Ew / 2.0, yw + El)

    assert yc - S / 2.0 - Tl >= yw + 0.5, (
        "transfer stair reaches the platform wall: shorten transfer_length or lengthen flight1_length")
    assert Ex + Ew / 2.0 + sw <= P_len + sw, "exit corridor does not fit on the platform"
    assert a - stw >= -sw, "perpendicular flight sticks out past the platform's left end"
    assert R0 + S / 2.0 + Tw / 2.0 <= R1, "transfer stair does not fit in the hall"
    assert R1 + stw <= corridor[0] - sw, "upper hall overlaps the exit corridor: lower stair_offset_x"
    assert -sw < fx0 <= a and a + W <= fx1, "the fan must be at least as wide as the staircase"
    assert fx1 < hall_e[0] - sw and hall_e[2] + sw < corridor[0] - sw, (
        "elevator entry overlaps the fan or the exit corridor")
    assert cw_e <= EWe and dw_e < cw_e, "elevator cabin wider than its entry, or door wider than cabin"
    assert cab[3] + stw <= ys + L1 - stw - 0.3 or cab[0] > R0 + stw, (
        "elevator cabin reaches the parallel flight: shorten the elevator or raise the staircase")

    obstacles: List[Polygon] = []
    deco_floor: List[dict] = []
    deco_top: List[dict] = []

    PLATFORM_C, STAIR_C, STEP_C = [214, 214, 206], [190, 186, 176], [150, 146, 136]
    DOWN_C, UP_C, TEXT_C = [30, 90, 160], [170, 60, 40], [40, 40, 40]

    # ---- floors (drawing) ----
    track_y0 = train_bot - g["track_margin"]
    deco_floor.append({"kind": "polygon", "points": _rect(-sw, track_y0, P_len + sw, train_top),
                       "color": [120, 110, 100]})
    deco_floor.append({"kind": "polygon", "points": _rect(0.0, 0.0, P_len, P_w), "color": PLATFORM_C})
    for ry in (train_bot + 0.55, train_top - 0.55):
        deco_floor.append({"kind": "line", "points": [(-sw, ry), (P_len + sw, ry)],
                           "color": [80, 80, 80], "width": 2})
    deco_floor.append({"kind": "polygon", "points": _rect(0.0, 0.0, P_len, g["yellow_width"]),
                       "color": [240, 200, 40], "over": True})
    # Floor in the two wall openings
    deco_floor.append({"kind": "polygon", "points": list(fan_poly), "color": PLATFORM_C})
    deco_floor.append({"kind": "polygon", "points": _rect(hall_e[0], P_w, hall_e[2], y_ed + stw),
                       "color": PLATFORM_C})
    deco_floor.append({"kind": "polygon", "points": _rect(*cab), "color": [205, 212, 224],
                       "elev_body": True})
    deco_floor.append({"kind": "polygon", "points": _rect(corridor[0], P_w, corridor[2], yw),
                       "color": PLATFORM_C})
    for rr in (flight1, flight2, transfer):
        deco_floor.append({"kind": "polygon", "points": _rect(*rr), "color": STAIR_C})
    deco_floor.append({"kind": "polygon", "points": _rect(*landing), "color": PLATFORM_C})
    arc_s = _arc_points(R0 + r, yc - W / 2.0, r, 180.0, 270.0, nf)
    arc_n = _arc_points(R0 + r, yc + W / 2.0, r, 90.0, 180.0, nf)
    hall_poly = arc_s + [(R1, yc - S / 2.0), (R1, yc + S / 2.0)] + arc_n
    deco_floor.append({"kind": "polygon", "points": hall_poly, "color": PLATFORM_C})
    deco_floor.append({"kind": "polygon", "points": _rect(*corridor), "color": PLATFORM_C})
    # Step lines
    for k in range(int(round(L1 / tread)) + 1):
        y = ys + k * tread
        deco_floor.append({"kind": "line", "points": [(a, y), (a + W, y)], "color": STEP_C, "width": 1})
    for k in range(int(round(L2 / tread)) + 1):
        x = a + W + k * tread
        deco_floor.append({"kind": "line", "points": [(x, ys + L1), (x, ys + L1 + W)],
                           "color": STEP_C, "width": 1})
    for k in range(int(round(Tl / tread)) + 1):
        y = transfer[1] + k * tread
        deco_floor.append({"kind": "line", "points": [(transfer[0], y), (transfer[2], y)],
                           "color": STEP_C, "width": 1})

    # ---- platform walls (physical) ----
    obstacles.append(_rect(-sw, P_w, fx0, yw))
    obstacles.append(_rect(fx1, P_w, hall_e[0], yw))
    obstacles.append(_rect(hall_e[2], P_w, corridor[0], yw))
    # Fan sides: solid triangles between the fan's slanted edges and the staircase walls
    for tri in ([(fx0, P_w), (a, ys), (fx0, ys)], [(fx1, P_w), (fx1, ys), (a + W, ys)]):
        obstacles.append(tri if signed_area(tri) > 0 else tri[::-1])
    # Elevator entry walls, door wall (with the door gap) and cabin
    obstacles.append(_rect(hall_e[0] - sw, P_w, hall_e[0], y_ed + stw))
    obstacles.append(_rect(hall_e[2], P_w, hall_e[2] + sw, y_ed + stw))
    obstacles.append(_rect(hall_e[0], y_ed, ex - dw_e / 2.0, y_ed + stw))
    obstacles.append(_rect(ex + dw_e / 2.0, y_ed, hall_e[2], y_ed + stw))
    obstacles.append(_rect(cab[0] - stw, y_ed + stw, cab[0], cab[3] + stw))
    obstacles.append(_rect(cab[2], y_ed + stw, cab[2] + stw, cab[3] + stw))
    obstacles.append(_rect(cab[0], cab[3], cab[2], cab[3] + stw))
    obstacles.append(_rect(corridor[2], P_w, P_len + sw, yw))
    obstacles.append(_rect(-sw, 0.0, 0.0, yw))                   # left wall
    obstacles.append(_rect(P_len, 0.0, P_len + sw, P_w))         # right wall

    # ---- staircase, hall, transfer and exit walls (physical) ----
    obstacles.append(_rect(a - stw, ys, a, yc + W / 2.0 + stw))  # flight 1 + landing, west
    obstacles.append(_rect(a + W, ys, a + W + stw, ys + L1))     # flight 1, east
    obstacles.append(_rect(a - stw, yc + W / 2.0, R0, yc + W / 2.0 + stw))   # landing + flight 2, north
    obstacles.append(_rect(a + W, ys + L1 - stw, R0, ys + L1))   # flight 2, south
    obstacles.append(_rect(R0 + r, yc + S / 2.0, R1 + stw, yc + S / 2.0 + stw))   # hall, north
    obstacles.append(_rect(R0 + r, yc - S / 2.0 - stw, transfer[0], yc - S / 2.0))  # hall, south (west)
    obstacles.append(_rect(transfer[2], yc - S / 2.0 - stw, R1 + stw, yc - S / 2.0))  # hall, south (east)
    obstacles.append(_rect(R1, yc - S / 2.0 - stw, R1 + stw, yc))  # hall, east of the south half
    obstacles.extend(_arc_wall(R0 + r, yc + W / 2.0, arc_n, stw))  # rounded corners
    obstacles.extend(_arc_wall(R0 + r, yc - W / 2.0, arc_s, stw))
    obstacles.append(_rect(transfer[0] - stw, transfer[1], transfer[0], transfer[3]))
    obstacles.append(_rect(transfer[2], transfer[1], transfer[2] + stw, transfer[3]))
    obstacles.append(_rect(corridor[0] - sw, yw, corridor[0], corridor[3]))
    obstacles.append(_rect(corridor[2], yw, corridor[2] + sw, corridor[3]))
    # Barrier between lanes (L-shape plus the hall division)
    obstacles.append(_rect(xc - bw / 2.0, ys, xc + bw / 2.0, yc + bw / 2.0))
    obstacles.append(_rect(xc - bw / 2.0, yc - bw / 2.0, R1, yc + bw / 2.0))

    # ---- staircase marks (drawing) ----
    deco_top.append({"kind": "line", "points": [(xc, ys), (xc, yc), (R1, yc)],
                     "color": [60, 60, 60], "width": 3})
    deco_top.append({"kind": "arrow", "points": [(R0 - 2.0, y_d), (a + W + 2.0, y_d)],
                     "color": DOWN_C, "width": 2})
    deco_top.append({"kind": "arrow", "points": [(x_d, ys + L1 - 1.0), (x_d, ys + 1.0)],
                     "color": DOWN_C, "width": 2})
    deco_top.append({"kind": "arrow", "points": [(x_u, ys + 1.0), (x_u, ys + L1 - 1.0)],
                     "color": UP_C, "width": 2})
    deco_top.append({"kind": "arrow", "points": [(a + W + 2.0, y_u), (R0 - 2.0, y_u)],
                     "color": UP_C, "width": 2})
    deco_top.append({"kind": "text", "points": [(R1 - 0.4, yc + S / 2.0 - 0.7)], "text": "BAJA",
                     "color": DOWN_C, "size": 12, "anchor": "e"})
    deco_top.append({"kind": "text", "points": [(transfer[2] + 0.4, (transfer[1] + transfer[3]) / 2.0)],
                     "text": "TRANSBORDO", "color": UP_C, "size": 12, "anchor": "w"})
    deco_top.append({"kind": "text", "points": [(Ex, yw + El / 2.0)], "text": "SALIDA",
                     "color": TEXT_C, "size": 12, "anchor": "c"})
    deco_top.append({"kind": "text", "points": [(ex, cab[3] + stw + 0.6)], "text": "ASCENSOR",
                     "color": TEXT_C, "size": 12, "anchor": "c"})
    deco_top.append({"kind": "line", "points": [(ex - dw_e / 2.0, y_ed - 0.05), (ex + dw_e / 2.0, y_ed - 0.05)],
                     "color": [40, 160, 70], "width": 3, "elev_door": True})

    # ---- train ----
    cars: List[Car] = []
    edge_blockers: List[Tuple[float, float]] = []   # x-intervals of platform edge with no train
    edge_blockers.append((-sw, train_x0))
    n_doors = int(g["doors_per_car"])
    dw = g["door_width"]
    dfm, dfd = g["door_front_margin"], g["door_front_depth"]
    for ci in range(n_cars):
        cx0 = train_x0 + ci * (c_len + c_gap)
        cx1 = cx0 + c_len
        interior = (cx0 + cwall, train_bot + cwall, cx1 - cwall, train_top - cwall)
        car = Car(index=ci, x0=cx0, x1=cx1, interior=interior)
        deco_floor.append({"kind": "polygon", "points": _rect(cx0, train_bot, cx1, train_top),
                           "color": [236, 238, 242], "car_body": True})
        deco_top.append({"kind": "text", "points": [((cx0 + cx1) / 2.0, (train_bot + train_top) / 2.0)],
                         "text": f"COCHE {ci + 1}", "color": [150, 150, 160], "size": 14, "anchor": "c"})
        obstacles.append(_rect(cx0, train_bot, cx1, train_bot + cwall))
        obstacles.append(_rect(cx0, train_bot + cwall, cx0 + cwall, train_top - cwall))
        obstacles.append(_rect(cx1 - cwall, train_bot + cwall, cx1, train_top - cwall))
        door_xs = [cx0 + c_len * (2 * k + 1) / (2 * n_doors) for k in range(n_doors)]
        seg_x = cx0
        for k, dx in enumerate(door_xs):
            obstacles.append(_rect(seg_x, train_top - cwall, dx - dw / 2.0, train_top))
            seg_x = dx + dw / 2.0
            door = Door(car=ci, index=k, x=dx, width=dw,
                        approach=(dx, 0.9),
                        threshold=(dx, train_top - cwall / 2.0),
                        front=(dx - dw / 2.0 - dfm, train_top - cwall, dx + dw / 2.0 + dfm, dfd))
            car.doors.append(door)
            deco_top.append({"kind": "line",
                             "points": [(dx - dw / 2.0, train_top + 0.05), (dx + dw / 2.0, train_top + 0.05)],
                             "color": [40, 160, 70], "width": 3, "door": True})
        obstacles.append(_rect(seg_x, train_top - cwall, cx1, train_top))
        # Standing-spot grid
        ix0, iy0, ix1, iy1 = interior
        inset, spacing = g["spot_inset"], g["spot_spacing"]
        nx = int((ix1 - ix0 - 2 * inset) // spacing) + 1
        ny = int((iy1 - iy0 - 2 * inset) // spacing) + 1
        for sy in np.linspace(iy0 + inset, iy1 - inset, ny):
            for sx in np.linspace(ix0 + inset, ix1 - inset, nx):
                car.spots.append(Spot(float(sx), float(sy), float(iy1 - sy),
                                      car.in_door_zone(float(sx), float(sy))))
        cars.append(car)
        if ci < n_cars - 1:
            edge_blockers.append((cx1, cx1 + c_gap))
    edge_blockers.append((train_x0 + train_len, P_len + sw))
    # Platform edge where there is no train (physical): fills the gap between
    # the platform and the track so nobody walks onto the rails.
    for bx0, bx1 in edge_blockers:
        if bx1 - bx0 > 1e-6:
            obstacles.append(_rect(bx0, train_top - cwall, bx1, 0.0))
    # Yellow line: solid along the edge, open only in front of each door
    yl, ym = g["yellow_width"], g["yellow_gap_margin"]
    gaps = sorted((c.doors[k].x - dw / 2.0 - ym, c.doors[k].x + dw / 2.0 + ym)
                  for c in cars for k in range(len(c.doors)))
    lx = 0.0
    for gx0, gx1 in gaps + [(P_len, P_len)]:
        if gx0 - lx > 1e-6:
            obstacles.append(_rect(lx, 0.0, gx0, yl))
        lx = gx1

    # ---- elevator cabin (a car of its own, doors on its bottom wall) ----
    e_door = Door(car=n_cars, index=0, x=ex, width=dw_e, approach=(ex, y_ed - 0.9),
                  threshold=(ex, y_ed + stw / 2.0),
                  front=(ex - dw_e / 2.0 - 0.3, y_ed - 1.2, ex + dw_e / 2.0 + 0.3, y_ed + stw))
    elevator = Car(index=n_cars, x0=cab[0], x1=cab[2], interior=cab, doors=[e_door], door_side="bottom")
    inset, spacing = g["spot_inset"], g["spot_spacing"]
    nx = int((cab[2] - cab[0] - 2 * inset) // spacing) + 1
    ny = int((cab[3] - cab[1] - 2 * inset) // spacing) + 1
    for sy in np.linspace(cab[1] + inset, cab[3] - inset, ny):
        for sx in np.linspace(cab[0] + inset, cab[2] - inset, nx):
            elevator.spots.append(Spot(float(sx), float(sy), float(sy - cab[1]), False))

    # ---- paths, spawn / retire points and zones (local) ----
    down_path = [(R0 - 0.5, y_d), (x_d, y_d), (x_d, ys), (x_d, P_w - 1.5)]
    up_transfer_path = [(x_u, P_w - 0.8), (x_u, ys), (x_u, y_u), (Tx - 1.0, y_u),
                        (Tx, yc - S / 2.0), (Tx, yc - S / 2.0 - Tl + 0.4)]
    exit_path = [(Ex, P_w - 0.8), (Ex, yw), (Ex, yw + El - 0.4)]
    elevator_up_path = [(ex, P_w - 0.8), e_door.approach, e_door.threshold]
    elevator_out_path = [e_door.threshold, e_door.approach, (ex, P_w - 0.8)]
    guards = [(float(gx), float(gy)) for gx, gy in g["guards"]]
    guard_attend = [(gx, gy - float(g["guard_attend"])) for gx, gy in guards]
    down_spawn = (R1 - 0.8, yc + 0.6, R1 - 0.2, yc + S / 2.0 - 0.6)
    robot_spawn = (R1 - 0.5, yc + S / 4.0)
    zones: Dict[str, List[Rect]] = {
        "car": [c.interior for c in cars],
        "door_front": [d.front for c in cars for d in c.doors],
        # From the train face, so the strip between platform edge and train has a zone too.
        "platform": [(0.0, train_top, P_len, P_w), (fx0, P_w, fx1, ys),
                     (corridor[0], P_w, corridor[2], yw)],
        "elevator": [cab],
        "elevator_hall": [(hall_e[0], P_w, hall_e[2], y_ed + stw)],
        "stair": [flight1, flight2, transfer],
        "landing": [landing],
        "corridor": [corridor],
        "room": [room],
    }

    # ---- centre the whole layout on the origin ----
    bx0, bx1 = -sw, P_len + sw
    by0, by1 = track_y0, yc + S / 2.0 + stw
    ox, oy = -(bx0 + bx1) / 2.0, -(by0 + by1) / 2.0

    def T(p: Point) -> Point:
        return (round(p[0] + ox, 4), round(p[1] + oy, 4))

    def Tr(rr: Rect) -> Rect:
        return (rr[0] + ox, rr[1] + oy, rr[2] + ox, rr[3] + oy)

    obstacles = [[T(p) for p in poly] for poly in obstacles]
    for d in deco_floor + deco_top:
        d["points"] = [T(p) for p in d["points"]]
    for car in cars:
        car.x0 += ox
        car.x1 += ox
        car.interior = Tr(car.interior)
        for door in car.doors:
            door.x += ox
            door.approach = T(door.approach)
            door.threshold = T(door.threshold)
            door.front = Tr(door.front)
        for s in car.spots:
            s.x += ox
            s.y += oy
    zones = {k: [Tr(rr) for rr in v] for k, v in zones.items()}
    elevator.x0 += ox
    elevator.x1 += ox
    elevator.interior = Tr(elevator.interior)
    e_door.x += ox
    e_door.approach, e_door.threshold, e_door.front = (T(e_door.approach), T(e_door.threshold),
                                                       Tr(e_door.front))
    for s in elevator.spots:
        s.x += ox
        s.y += oy

    for poly in obstacles:
        assert signed_area(poly) > 0, "obstacle polygons must be counter-clockwise"

    down_path = [T(p) for p in down_path]
    up_transfer_path = [T(p) for p in up_transfer_path]
    exit_path = [T(p) for p in exit_path]
    return MetroLayout(
        geometry=g,
        obstacles=obstacles,
        decorations=deco_floor + deco_top,
        cars=cars,
        platform=Tr((0.0, 0.0, P_len, P_w)),
        bounds=Tr((bx0, by0, bx1, by1)),
        down_path=down_path,
        up_transfer_path=up_transfer_path,
        exit_path=exit_path,
        down_spawn=Tr(down_spawn),
        robot_spawn=T(robot_spawn),
        transfer_retire=up_transfer_path[-1],
        exit_retire=exit_path[-1],
        zones=zones,
        lane_half_width=W / 4.0,
        platform_entry=down_path[-1],
        elevator=elevator,
        elevator_up_path=[T(p) for p in elevator_up_path],
        elevator_out_path=[T(p) for p in elevator_out_path],
        elevator_hall=Tr((hall_e[0], P_w, hall_e[2], y_ed)),
        yellow_y=yl + oy,
        guards=[T(p) for p in guards],
        guard_attend=[T(p) for p in guard_attend],
        offset=(ox, oy),
    )
