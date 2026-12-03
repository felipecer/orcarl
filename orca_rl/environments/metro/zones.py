"""Named zones of a scenario and the ORCA tolerance each one imposes.

A zone is a set of axis-aligned rectangles with a priority. ``ZoneMap.classify``
returns the name of the highest-priority zone that contains a point.
``ZoneParams.apply`` turns an agent's base ORCA profile into the profile it
uses inside the zone: horizons and neighbour distance are scaled and capped,
never raised above the base value.

The module depends on neither RVO2 nor the crowd manager, so it can be wrapped
in a simulation dynamic later without changes.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Sequence, Tuple

Rect = Tuple[float, float, float, float]


@dataclass(frozen=True)
class Profile:
    time_horizon: float
    time_horizon_obst: float
    neighbor_dist: float


@dataclass(frozen=True)
class Floors:
    th: float = 0.25
    tho: float = 0.25
    nd: float = 0.5


@dataclass(frozen=True)
class ZoneParams:
    th_scale: float = 1.0
    th_max: Optional[float] = None
    tho_scale: float = 1.0
    tho_max: Optional[float] = None
    nd_scale: float = 1.0
    nd_max: Optional[float] = None
    stair: bool = False           # stair speed cap applies

    def apply(self, base: Profile, floors: Floors) -> Profile:
        def f(b, scale, cap, floor):
            v = b * scale
            if cap is not None:
                v = min(v, cap)
            return max(v, min(b, floor))   # never above base, never below floor (unless base is)
        return Profile(
            f(base.time_horizon, self.th_scale, self.th_max, floors.th),
            f(base.time_horizon_obst, self.tho_scale, self.tho_max, floors.tho),
            f(base.neighbor_dist, self.nd_scale, self.nd_max, floors.nd),
        )


NEUTRAL = ZoneParams()


class ZoneMap:
    def __init__(self, zones: Dict[str, List[Rect]], priority: Sequence[str],
                 outside: str = "outside"):
        self.priority = [z for z in priority if z in zones]
        self.zones = zones
        self.outside = outside

    def classify(self, x: float, y: float) -> str:
        for name in self.priority:
            for (x0, y0, x1, y1) in self.zones[name]:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    return name
        return self.outside


_PARAM_KEYS = {f.name for f in fields(ZoneParams)} - {"stair"}
_FLOOR_KEYS = {f.name for f in fields(Floors)}


def _zone_params(name: str, p: Optional[dict], stair: bool) -> ZoneParams:
    p = p or {}
    for k in p:
        if k not in _PARAM_KEYS:
            raise ValueError(f"unknown zone parameter '{k}' in zone '{name}'")
    return ZoneParams(**{k: (None if v is None else float(v)) for k, v in p.items()}, stair=stair)


def load_zone_params(cfg: Optional[dict], stair_zones: Sequence[str] = ("stair",)
                     ) -> Tuple[Dict[str, ZoneParams], Floors, Dict[str, ZoneParams]]:
    """Build the per-zone parameters, the floors and the no-train overrides from
    a ``zones`` config block.

    ``floors`` holds the floors; ``no_train`` maps zone names to the parameters
    they use while no train is boarding; every other key is a zone name mapped
    to its parameters (``{}`` or absent = neutral). The stair cap is set by the
    code for the zones in ``stair_zones``, not by the config.
    """
    cfg = dict(cfg or {})
    no_train_cfg = cfg.pop("no_train", None) or {}
    fl = cfg.pop("floors", None) or {}
    for k in fl:
        if k not in _FLOOR_KEYS:
            raise ValueError(f"unknown zone floor key: {k}")
    floors = Floors(**{k: float(v) for k, v in fl.items()})
    params = {name: _zone_params(name, p, name in stair_zones) for name, p in cfg.items()}
    for name in stair_zones:
        params.setdefault(name, ZoneParams(stair=True))
    no_train = {name: _zone_params(name, p, name in stair_zones) for name, p in no_train_cfg.items()}
    return params, floors, no_train
