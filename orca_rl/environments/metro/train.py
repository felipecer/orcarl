"""State machine of the train at the metro-station platform.

The train arrives, keeps its doors closed for a moment, opens them for
alighting only, then for alighting and boarding, closes them once every door
is clear, departs and, after the headway, the next train arrives. Arrival and
departure are not animated: the renderer hatches the cars and shows a label.

The class holds no RVO2 state; ``CrowdManager`` drives it once per step and
asks it what is allowed (``alighting_allowed``, ``boarding_allowed``). The
reference headway is Santiago's Line 1 at peak (CBTC target below 100 s); the
door times are assumptions, all configurable in ``metro.train``.

The elevator runs the same cycle with its own parameters (``metro.elevator``,
``DEFAULT_ELEVATOR``); ``name`` only changes the labels.
"""

from __future__ import annotations

from typing import Optional, Tuple

ARRIVED, ALIGHT_ONLY, OPEN, CLOSING, CLOSED = "arrived", "alight_only", "open", "closing", "closed"
DEPARTING, EMPTY, ARRIVING = "departing", "empty", "arriving"
STATES = (ARRIVED, ALIGHT_ONLY, OPEN, CLOSING, CLOSED, DEPARTING, EMPTY, ARRIVING)

DEFAULT_TRAIN = {
    "enabled": True,
    "headway": 100.0,              # s between arrivals (Santiago L1 peak: ~100-120 s)
    "first_arrival": 10.0,         # s from the start until the first train stops
    "hold_closed": 3.0,            # s stopped with closed doors after arriving
    "alight_only": 2.0,            # s with doors open for alighting only
    "open_time": 20.0,             # s of alighting and boarding
    "max_hold": 15.0,              # s at most waiting for the doors to clear
    "closed_before_depart": 2.0,   # s stopped with closed doors before departing
    "move_time": 8.0,              # s of departure and of arrival
    "door_clear_radius": 0.6,      # m around a threshold that must be clear to close
}

DEFAULT_ELEVATOR = {
    "enabled": True,
    "headway": 40.0,
    "first_arrival": 6.0,
    "hold_closed": 1.0,
    "alight_only": 5.0,
    "open_time": 8.0,
    "max_hold": 6.0,
    "closed_before_depart": 1.0,
    "move_time": 5.0,
    "door_clear_radius": 0.5,
    "capacity": 8,                 # riders it takes up per trip
    "arrivals": [3, 8],            # passengers it brings per trip (uniform, inclusive)
    "alight_window": 3.0,          # s after the doors open; each arriving passenger starts in it
}

PRESENT = (ARRIVED, ALIGHT_ONLY, OPEN, CLOSING, CLOSED)
DOORS_OPEN = (ALIGHT_ONLY, OPEN, CLOSING)
HATCHED = (DEPARTING, EMPTY, ARRIVING)


class Train:
    def __init__(self, cfg: Optional[dict], dt: float, name: str = "METRO",
                 defaults: Optional[dict] = None):
        self.cfg = dict(DEFAULT_TRAIN if defaults is None else defaults)
        self.cfg.update(cfg or {})
        self.name = name
        self.dt = dt
        self.reset()

    def reset(self):
        """Start with the first train ``first_arrival`` s away (doors open for good when disabled)."""
        self.t_in_state = 0.0
        self.t_since_arrival = 0.0
        self.version = 0
        if not self.enabled:
            self.state = OPEN
            return
        first, move = float(self.cfg["first_arrival"]), float(self.cfg["move_time"])
        if first <= 0:
            self.state = ARRIVED              # standing at the platform from the start
        elif first > move:
            # EMPTY lasts headway - busy - move_time; set busy so that it lasts first - move.
            self.state = EMPTY
            self.t_since_arrival = float(self.cfg["headway"]) - first
        else:
            self.state = ARRIVING
            self.t_in_state = move - first

    @property
    def enabled(self) -> bool:
        return bool(self.cfg["enabled"])

    # ----------------------------------------------------------- queries
    @property
    def present(self) -> bool:
        return self.state in PRESENT

    @property
    def doors_open(self) -> bool:
        return self.state in DOORS_OPEN

    @property
    def alighting_allowed(self) -> bool:
        return self.state in DOORS_OPEN

    @property
    def boarding_allowed(self) -> bool:
        return self.state == OPEN

    @property
    def hatched(self) -> bool:
        return self.state in HATCHED

    def _duration(self, state: str) -> float:
        c = self.cfg
        if state == EMPTY:
            busy = self.t_since_arrival - self.t_in_state      # time spent before EMPTY
            return max(0.0, float(c["headway"]) - busy - float(c["move_time"]))
        return {ARRIVED: c["hold_closed"], ALIGHT_ONLY: c["alight_only"], OPEN: c["open_time"],
                CLOSING: c["max_hold"], CLOSED: c["closed_before_depart"],
                DEPARTING: c["move_time"], ARRIVING: c["move_time"]}[state]

    def remaining(self) -> float:
        return max(0.0, float(self._duration(self.state)) - self.t_in_state)

    def label(self) -> Tuple[str, int]:
        """Text shown over the track and the whole seconds it depends on (-1: none)."""
        if self.state == DEPARTING:
            return f"{self.name} SALIENDO", -1
        if self.state == ARRIVING:
            return f"{self.name} LLEGANDO", -1
        if self.state == EMPTY:
            s = int(self.remaining() + float(self.cfg["move_time"]) + 0.999)
            return (f"PRÓXIMO {self.name} EN {s} s" if self.name == "METRO"
                    else f"{self.name} EN {s} s"), s
        return "", -1

    # ------------------------------------------------------------ advance
    def step(self, doors_clear: bool = True) -> Optional[str]:
        """Advance one step. Returns the state entered, if any.

        *doors_clear* says whether every door is free of people; CLOSING waits for
        it, up to ``max_hold``.
        """
        if not self.enabled:
            return None
        self.t_in_state += self.dt
        self.t_since_arrival += self.dt
        s = self.state
        if s == CLOSING:
            if not (doors_clear or self.t_in_state >= float(self.cfg["max_hold"]) - 1e-9):
                return None
        elif self.t_in_state < float(self._duration(s)) - 1e-9:
            return None
        nxt = STATES[(STATES.index(s) + 1) % len(STATES)]
        self.state, self.t_in_state = nxt, 0.0
        if nxt == ARRIVED:
            self.t_since_arrival = 0.0
        self.version += 1
        return nxt
