"""Tests for the metro-station scenario."""
import math
import os

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from orca_rl import world_file  # noqa: E402
from orca_rl.environments.metro.layout import (ZONE_PRIORITY, build_layout,  # noqa: E402
                                                       signed_area)

WORLD = world_file("metro")


def _inside(poly, p):
    """Point-in-polygon (ray casting)."""
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
    return inside


def _seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def _poly_dist(poly, p):
    """Distance from p to a polygon (0 inside)."""
    if _inside(poly, p):
        return 0.0
    return min(_seg_dist(p, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def _blocked(lay, p):
    return any(_inside(poly, p) for poly in lay.obstacles)


def _sample(path, step=0.1):
    pts = []
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / step))
        pts += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
    return pts


def _in_rect(r, p):
    return r[0] <= p[0] <= r[2] and r[1] <= p[1] <= r[3]


def _zone(lay, p):
    for name in ZONE_PRIORITY:
        if any(_in_rect(r, p) for r in lay.zones.get(name, [])):
            return name
    return "outside"


class TestLayout:
    def test_obstacles_are_ccw(self):
        lay = build_layout()
        assert lay.obstacles
        assert all(signed_area(p) > 0 for p in lay.obstacles)

    def test_doors(self):
        lay = build_layout()
        g = lay.geometry
        assert len(lay.cars) == 4
        assert len(lay.doors) == 16
        for door in lay.doors:
            # The door threshold is free space and has free space on both sides of the wall
            for p in (door.threshold, door.approach):
                assert not any(_inside(poly, p) for poly in lay.obstacles)
            # The wall is solid just beyond the door edges
            for dx in (-1, 1):
                edge = (door.x + dx * (g["door_width"] / 2 + 0.05), door.threshold[1])
                assert any(_inside(poly, edge) for poly in lay.obstacles)

    def test_dimensions(self):
        lay = build_layout()
        g = lay.geometry
        x0, y0, x1, y1 = lay.platform
        assert math.isclose(x1 - x0, g["platform_length"])
        assert math.isclose(y1 - y0, g["platform_width"])
        train = lay.cars[-1].x1 - lay.cars[0].x0
        assert math.isclose(train, 4 * g["car_length"] + 3 * g["car_gap"])
        bx0, by0, bx1, by1 = lay.bounds
        assert math.isclose(bx0 + bx1, 0.0, abs_tol=1e-6)
        assert math.isclose(by0 + by1, 0.0, abs_tol=1e-6)

    def test_paths_are_free(self):
        lay = build_layout()
        x0, y0, x1, y1 = lay.down_spawn
        points = [lay.robot_spawn, ((x0 + x1) / 2, (y0 + y1) / 2)]
        for path in (lay.down_path, lay.up_transfer_path, lay.exit_path):
            points += path
            for p in _sample(path):
                assert min(_poly_dist(poly, p) for poly in lay.obstacles) >= 0.3, p
        for p in points:
            assert not _blocked(lay, p), p

    def test_barrier_separates_lanes(self):
        lay = build_layout()
        f1, f2, _ = lay.zones["stair"]
        land = lay.zones["landing"][0]
        xc, yc = (f1[0] + f1[2]) / 2, (f2[1] + f2[3]) / 2
        q = (f1[2] - f1[0]) / 4
        pairs = [((xc - q, (f1[1] + f1[3]) / 2), (xc + q, (f1[1] + f1[3]) / 2)),      # flight 1
                 ((xc - q, yc + q), (xc + q, yc - q)),                                # landing
                 (((f2[0] + f2[2]) / 2, yc + q), ((f2[0] + f2[2]) / 2, yc - q))]       # flight 2
        assert land[0] < xc < land[2]
        for a, b in pairs:
            assert not _blocked(lay, a) and not _blocked(lay, b)
            assert any(_blocked(lay, p) for p in _sample([a, b], 0.01)), (a, b)

    def test_room_and_fillets(self):
        lay = build_layout()
        g = lay.geometry
        R0, ry0, R1, ry1 = lay.zones["room"][0]
        yc, S, W = (ry0 + ry1) / 2, g["room_size"], g["stair_width"]
        r = (S - W) / 2
        for p in [((R0 + R1) / 2, yc + S / 4), ((R0 + R1) / 2, yc - S / 4),
                  (R0 + 0.3, yc + W / 2 - 0.3), (R0 + 0.3, yc - W / 2 + 0.3)]:
            assert not _blocked(lay, p), p
        for sgn in (1, -1):
            cx, cy = R0 + r, yc + sgn * W / 2
            d = r + g["stair_wall"] / 2
            p = (cx - d / math.sqrt(2), cy + sgn * d / math.sqrt(2))
            assert _blocked(lay, p), p

    def test_transfer_clear_of_platform(self):
        lay = build_layout()
        transfer = lay.zones["stair"][2]
        wall_top = lay.platform[3] + lay.geometry["station_wall"]
        assert transfer[1] > wall_top

    def test_zones_cover_paths(self):
        lay = build_layout()
        stair, landing = lay.zones["stair"], lay.zones["landing"][0]
        for path in (lay.down_path, lay.up_transfer_path, lay.exit_path):
            for p in _sample(path):
                z = _zone(lay, p)
                assert z != "outside", p
                if any(_in_rect(r, p) for r in stair):
                    assert z == "stair", p
                elif _in_rect(landing, p):
                    assert z == "landing", p
        for car in lay.cars:
            assert _zone(lay, car.centre) == "car"
        for door in lay.doors:
            assert _zone(lay, door.approach) == "door_front"

    def test_spots(self):
        lay = build_layout()
        for car in lay.cars:
            assert car.capacity > 40
            for s in car.spots:
                assert not _blocked(lay, (s.x, s.y))
                if not s.door_zone:
                    assert not car.in_door_zone(s.x, s.y)


@pytest.mark.slow
def test_episode_smoke():
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=3)
    env.crowd.onboard_cfg["fill"] = 0.0      # thresholds below are for the boarding crowd alone
    env.crowd.train.cfg["enabled"] = False   # one train standing with open doors
    env.reset(seed=3)
    lay = env.layout
    px0, py0, px1, py1 = lay.platform
    zero = np.zeros(2, dtype=np.float32)
    info = {}
    for _ in range(600):
        _, _, _, truncated, info = env.step(zero)
        for aid in env.crowd.active_ids():
            v = env.engine.sim.get_agent_position(aid)
            p = (v.x(), v.y())
            assert np.isfinite(p).all()
            assert not any(_inside(poly, p) for poly in lay.obstacles), (aid, p)
            # Below the platform edge only inside a car (never on the track)
            if p[1] < py0 - 0.3:
                assert lay.car_containing(*p) >= 0, (aid, p)
        if truncated:
            break
    per_car = info["settled_per_car"]
    assert sum(per_car) > 10
    assert max(per_car) - min(per_car) <= 0.75 * sum(per_car)
    assert per_car[0] >= 1
    assert info["retired_exit"] >= 1
    assert info["door_zone_settles"] <= 3
    assert info["pool_exhausted"] == 0


@pytest.mark.slow
def test_transfer_route_smoke(tmp_path):
    import yaml
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    cfg = yaml.safe_load(WORLD.read_text())
    cfg["metro"]["crowd"]["up_rate"] = 0.5
    world = tmp_path / "metro_transfer.yaml"
    world.write_text(yaml.safe_dump(cfg))
    env = MetroStationEnv(config_file=str(world), render_mode=None, seed=3)
    env.reset(seed=3)
    zero = np.zeros(2, dtype=np.float32)
    info = {}
    for _ in range(450):
        _, _, _, truncated, info = env.step(zero)
        if truncated:
            break
    assert info["retired_transfer"] >= 1


class TestZones:
    def _params(self):
        import yaml
        from orca_rl.environments.metro.zones import load_zone_params
        cfg = yaml.safe_load(WORLD.read_text())["metro"]["zones"]
        return load_zone_params(cfg)

    def test_zone_params_apply(self):
        from orca_rl.environments.metro.zones import NEUTRAL, Profile
        params, floors, _ = self._params()
        shy = Profile(31 * 0.15, 2.0, 5.0)
        tense = Profile(12 * 0.15, 2.0, 29.0)
        expected = {
            shy: {"platform": (2.0, 3.0), "door_front": (1.0, 2.0), "car": (0.4, 1.25)},
            tense: {"platform": (1.08, 8.0), "door_front": (0.72, 4.0), "car": (0.36, 2.0)},
        }
        for base, by_zone in expected.items():
            for zone, (th, nd) in by_zone.items():
                got = params[zone].apply(base, floors)
                assert math.isclose(got.time_horizon, th, abs_tol=1e-6), (zone, got)
                assert math.isclose(got.neighbor_dist, nd, abs_tol=1e-6), (zone, got)
                assert got.time_horizon <= base.time_horizon
                assert got.time_horizon_obst <= base.time_horizon_obst
                assert got.neighbor_dist <= base.neighbor_dist
            assert NEUTRAL.apply(base, floors) == base
            assert params["room"].apply(base, floors) == base
        assert params["stair"].stair and not params["platform"].stair

    def test_unknown_zone_key(self):
        from orca_rl.environments.metro.zones import load_zone_params
        with pytest.raises(ValueError, match="th_maxx"):
            load_zone_params({"car": {"th_maxx": 1.0}})

    def test_zone_classify_priority(self):
        from orca_rl.environments.metro.zones import ZoneMap
        lay = build_layout()
        zm = ZoneMap(lay.zones, ZONE_PRIORITY)
        car = lay.cars[0]
        door = car.doors[0]
        # The door-front rectangle reaches the car interior's door-side edge
        assert zm.classify(door.x, car.interior[3]) == "car"
        assert zm.classify(*door.threshold) == "door_front"
        assert zm.classify(*door.approach) == "door_front"
        assert zm.classify(0.0, 50.0) == "outside"


def _quiet_env(seed=3):
    """Env without passengers on board, without the train and elevator cycles and
    without guard visits (their start, moves and departures set ORCA parameters
    outside zone changes)."""
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=seed)
    env.crowd.onboard_cfg["fill"] = 0.0
    env.crowd.train.cfg["enabled"] = False
    env.crowd.elevator.cfg["enabled"] = False
    env.crowd.cfg["guard_share"] = 0.0
    env.reset(seed=seed)
    return env


@pytest.mark.slow
def test_profile_restored():
    from orca_rl.environments.metro.crowd import WALKING
    env = _quiet_env()
    crowd = env.crowd
    crowd.cfg["down_rate"] = crowd.cfg["up_rate"] = 0.0
    crowd.robot_cfg["spawn_time"] = 1e9
    lay = env.layout
    st = crowd._take_parked()
    route = list(lay.up_transfer_path)
    crowd._activate(st, "up", route[0], route, [0.5] * len(route))
    st.dest = "transfer"
    sim = env.engine.sim
    assert st.zone == "platform"
    plat = crowd.zone_params["platform"].apply(st.base, crowd.floors)
    assert math.isclose(sim.get_agent_time_horizon(st.aid), plat.time_horizon, rel_tol=1e-6)
    assert math.isclose(sim.get_agent_neighbor_dist(st.aid), plat.neighbor_dist, rel_tol=1e-6)
    zero = np.zeros(2, dtype=np.float32)
    for _ in range(200):
        env.step(zero)
        if st.zone == "stair":
            break
    assert st.status == WALKING and st.zone == "stair"
    assert math.isclose(sim.get_agent_time_horizon(st.aid), st.base.time_horizon, rel_tol=1e-6)
    assert math.isclose(sim.get_agent_neighbor_dist(st.aid), st.base.neighbor_dist, rel_tol=1e-6)
    assert math.isclose(sim.get_agent_time_horizon_obst(st.aid), st.base.time_horizon_obst, rel_tol=1e-6)


class _CountingSim:
    """Proxy around the RVO2 simulator that records time-horizon setter calls."""

    def __init__(self, sim):
        self._sim = sim
        self.calls = []

    def set_agent_time_horizon(self, aid, v):
        self.calls.append(aid)
        return self._sim.set_agent_time_horizon(aid, v)

    def __getattr__(self, name):
        return getattr(self._sim, name)


@pytest.mark.slow
def test_setters_only_on_change():
    from unittest import mock
    from orca_rl.environments.metro.crowd import PARKED, CrowdManager
    env = _quiet_env()
    proxy = _CountingSim(env.engine.sim)
    zero = np.zeros(2, dtype=np.float32)
    total = active_steps = 0
    with mock.patch.object(CrowdManager, "sim", new=property(lambda self: proxy)):
        prev = {st.aid: (st.status, st.zone) for st in env.crowd.agents}
        for _ in range(400):
            proxy.calls.clear()
            env.step(zero)
            for aid in set(proxy.calls):
                st = env.crowd.agents[aid]
                p_status, p_zone = prev[aid]
                assert p_status == PARKED or st.status == PARKED or p_zone != st.zone, aid
            total += len(proxy.calls)
            active_steps += sum(1 for st in env.crowd.agents if st.status != PARKED)
            prev = {st.aid: (st.status, st.zone) for st in env.crowd.agents}
    assert 0 < total < 0.1 * active_steps


@pytest.mark.slow
def test_spot_reservation_unique():
    from orca_rl.environments.metro.crowd import INSIDE, SETTLED
    env = _quiet_env()
    crowd = env.crowd
    zero = np.zeros(2, dtype=np.float32)
    reserved = 0
    for _ in range(600):
        env.step(zero)
        for ci, owners in enumerate(crowd.spot_owner):
            taken = [a for a in owners if a != -1]
            assert len(taken) == len(set(taken)), (ci, taken)
            for k, aid in enumerate(owners):
                if aid == -1:
                    continue
                st = crowd.agents[aid]
                assert st.status in (INSIDE, SETTLED) and st.car == ci and st.spot == k, (aid, st)
            reserved += len(taken)
    assert reserved > 0


def test_door_choice_probabilities():
    from orca_rl.environments.metro.crowd import (DEFAULT_DOOR_CHOICE, door_cost,
                                                          door_probabilities)
    prm = DEFAULT_DOOR_CHOICE
    costs = [door_cost(5.0, 1.3, q, 0.2, False, prm) for q in (0, 6)]
    prob = door_probabilities(costs, prm["temperature"])
    assert math.isclose(prob.sum(), 1.0)
    assert prob[1] < prob[0]
    costs = [door_cost(d, 1.3, 0, ld, oc, prm)
             for d, ld, oc in ((4.0, 0.1, False), (3.0, 0.9, False), (2.0, 0.1, True))]
    prob = door_probabilities(costs, 1e-3)
    assert math.isclose(prob.sum(), 1.0)
    assert int(np.argmax(prob)) == int(np.argmin(costs)) and prob.max() > 0.999


@pytest.mark.slow
def test_robot_fixed_door(tmp_path):
    import yaml
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    cfg = yaml.safe_load(WORLD.read_text())
    cfg["metro"]["robot"].update({"car": 3, "door": 2})
    cfg["metro"]["train"]["enabled"] = False      # the robot stays in its car
    world = tmp_path / "metro_robot.yaml"
    world.write_text(yaml.safe_dump(cfg))
    env = MetroStationEnv(config_file=str(world), render_mode=None, seed=3)
    env.reset(seed=3)
    zero = np.zeros(2, dtype=np.float32)
    rob = env.crowd.agents[0]
    passed_entry = False
    for _ in range(300):
        env.step(zero)
        passed_entry = passed_entry or rob.zone in ("platform", "door_front", "car")
    assert passed_entry
    door = sorted(env.layout.cars[2].doors, key=lambda d: d.x)[1]
    assert rob.car == 2 and rob.door == door.index and rob.door_obj is door
    assert rob.route[-1] == door.threshold


@pytest.mark.slow
def test_onboard_initial():
    from orca_rl.environments.metro.crowd import SETTLED
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=1)
    first = env.crowd.train.cfg["first_arrival"]
    env.crowd.robot_cfg["spawn_time"] = first + 1.0     # warm-up ends with the doors still closed
    env.reset(seed=1)
    crowd, lay = env.crowd, env.layout
    assert crowd.counts["trains"] == 1
    fill = crowd.onboard_cfg["fill"]
    expected = sum(int(round(fill * len(c.spots))) for c in lay.cars)
    s = crowd.summary()
    assert s["onboard_alight"] + s["onboard_stay"] == expected
    assert s["onboard_alight"] > 0 and s["onboard_stay"] > 0
    taken = [a for owners in crowd.spot_owner[:len(lay.cars)] for a in owners if a != -1]
    assert len(taken) == len(set(taken)) == s["onboard_stay"]
    stay = [st for st in crowd.agents if st.onboard == "stay"]
    assert all(st.status == SETTLED for st in crowd.agents if st.onboard in ("alight", "stay"))
    zero = np.zeros(2, dtype=np.float32)
    for _ in range(120):                     # 24 s: before the first train departs
        env.step(zero)
    s = crowd.summary()
    assert s["retired_exit"] + s["retired_transfer"] >= 1
    assert s["onboard_moves"] >= 1
    for st in stay:                          # in its car, or moving to a spot in it
        assert lay.car_containing(*crowd._pos(st.aid)) == st.car or st.status == "inside"


def test_train_state_machine():
    from orca_rl.environments.metro import train as T
    cfg = {"headway": 60.0, "hold_closed": 1.0, "alight_only": 1.0, "open_time": 5.0,
           "max_hold": 3.0, "closed_before_depart": 1.0, "move_time": 2.0, "first_arrival": 0.0}
    tr = T.Train(cfg, 0.5)
    assert tr.state == T.ARRIVED and not tr.doors_open
    seen, t, arrivals = [tr.state], 0.0, []
    for _ in range(int(130 / 0.5)):
        t += 0.5
        busy = tr.state == T.CLOSING and tr.t_in_state < 1.0     # 1 s with someone in a door
        e = tr.step(doors_clear=not busy)
        if e:
            seen.append(e)
        if e == T.ARRIVED:
            arrivals.append(t)
    assert seen[:9] == list(T.STATES) + [T.ARRIVED]
    assert arrivals[:2] == pytest.approx([60.0, 120.0])
    tr.reset()
    for _ in range(int((1.0 + 1.0) / 0.5)):
        tr.step()
    assert tr.state == T.OPEN and tr.boarding_allowed and tr.alighting_allowed
    tr = T.Train({"enabled": False}, 0.5)
    assert tr.state == T.OPEN and tr.step() is None


def test_hatch_lines_inside_rect():
    from orca_rl.environments.metro.metro_station import hatch_lines
    rect = (-3.0, -1.0, 5.0, 2.0)
    segs = hatch_lines(rect, 0.8)
    assert len(segs) > 5
    for (xa, ya), (xb, yb) in segs:
        for x, y in ((xa, ya), (xb, yb)):
            assert rect[0] - 1e-9 <= x <= rect[2] + 1e-9 and rect[1] - 1e-9 <= y <= rect[3] + 1e-9


@pytest.mark.slow
def test_train_cycle():
    from orca_rl.environments.metro import train as T
    from orca_rl.environments.metro.crowd import PARKED
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=1)
    env.crowd.train.cfg["first_arrival"] = 0.0       # train standing at t = 0
    env.crowd.robot_cfg["spawn_time"] = 0.0          # no warm-up
    env.reset(seed=1)
    crowd, lay = env.crowd, env.layout
    zero = np.zeros(2, dtype=np.float32)
    states, prev_car = [crowd.train.state], {}
    r = crowd.train.cfg["door_clear_radius"]
    for _ in range(550):                     # 110 s: one full cycle and the next arrival
        env.step(zero)
        tr = crowd.train
        if tr.state != states[-1]:
            states.append(tr.state)
            if tr.state == T.DEPARTING:
                assert all(lay.car_containing(*crowd._pos(st.aid)) < 0
                           for st in crowd.agents if st.status != PARKED)
        for st in crowd.agents:
            if st.status == PARKED:
                prev_car.pop(st.aid, None)
                continue
            p = crowd._pos(st.aid)
            c = lay.car_containing(*p)
            if c >= 0 and p[1] > lay.cars[c].interior[3] - 0.3:
                c = -1                           # brushing the doorway, not inside
            if st.kind in ("down", "robot"):
                if c >= 0 and prev_car.get(st.aid, -1) < 0 and st.aid in prev_car:
                    assert tr.state in (T.OPEN, T.CLOSING), tr.state      # entered a car
                if tr.state == T.ALIGHT_ONLY and st.status == "walking":
                    assert all(math.hypot(d.threshold[0] - crowd._pos(st.aid)[0],
                                          d.threshold[1] - crowd._pos(st.aid)[1]) >= r * 0.5
                               for d in lay.doors)
            prev_car[st.aid] = c
    assert states[:9] == list(T.STATES) + [T.ARRIVED]
    s = crowd.summary()
    assert s["trains"] == 2 and s["departed"] >= 1
    assert s["onboard_alight"] > 0


def test_reset_reseeds_only_with_seed():
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=5)
    # The first draw after the crowd reset is the robot's entry time.
    env.reset(seed=5)
    a = env.crowd.robot_spawn_t
    env.reset(seed=5)
    b = env.crowd.robot_spawn_t
    env.reset()
    c = env.crowd.robot_spawn_t
    assert a == b and b != c


def test_reward_formula():
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=2)
    env.reset(seed=2)
    _, r, done, trunc, _ = env.step(np.zeros(2))
    assert not done and not trunc and r == -1.0
    ms = float(env.max_step_count)
    assert env.calculate_reward(0, True, False) > 2 * ms - 1
    assert env.crowd.robot_progress() == 0.0


def test_obs_lidar_matches_two_paths():
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=2, use_lidar=True)
    obs, _ = env.reset(seed=2)
    assert env.observation_space.shape == (1158,) and obs.shape == (1158,)


def test_train_first_arrival():
    from orca_rl.environments.metro import train as T
    for first in (10.0, 5.0):                # longer and shorter than move_time
        tr = T.Train({"headway": 100.0, "move_time": 8.0, "first_arrival": first}, 0.2)
        assert tr.hatched
        t, arrivals = 0.0, []
        for _ in range(int(120 / 0.2)):
            t += 0.2
            if tr.step() == T.ARRIVED:
                arrivals.append(t)
        assert arrivals == pytest.approx([first, first + 100.0], abs=0.21)


def test_warmup_counter_starts_at_robot():
    from orca_rl.environments.metro.crowd import WALKING
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=4)
    env.reset(seed=4)
    crowd = env.crowd
    assert env.engine.get_step_count() == 0
    assert crowd.robot_spawned and crowd.agents[crowd.robot_id].status == WALKING
    assert crowd.counts["trains"] >= 1                  # a train has called before the robot
    wait = crowd.next_train_at_entry
    tc = crowd.train.cfg
    assert 0.0 <= wait <= tc["headway"] - 35.0 + 1e-9
    env.step(np.zeros(2, dtype=np.float32))
    assert env.engine.get_step_count() == 1


def test_stair_faces_car_2():
    lay = build_layout(__import__("yaml").safe_load(WORLD.read_text())["metro"]["geometry"])
    x_entry = lay.platform_entry[0]
    x0, _, x1, _ = lay.cars[1].interior
    assert x0 < x_entry < x1


def test_platform_zone_follows_train():
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=6)
    tc = env.crowd.train.cfg
    # Enter 5 s before boarding ends on the first train.
    env.crowd.robot_cfg["spawn_time"] = (tc["first_arrival"] + tc["hold_closed"] + tc["alight_only"]
                                         + tc["open_time"] - 5.0)
    env.reset(seed=6)
    crowd = env.crowd
    assert "platform" in crowd.no_train_params
    st = crowd._take_parked()
    p = crowd.layout.platform_entry
    route = [p, (p[0] + 30.0, p[1])]         # along the platform, through a door state change
    crowd._activate(st, "up", p, route, [0.5, 0.5])
    st.dest = "exit"
    sim = env.engine.sim
    def th():
        return sim.get_agent_time_horizon(st.aid)
    plat = crowd.zone_params["platform"].apply(st.base, crowd.floors)
    wait = crowd.no_train_params["platform"].apply(st.base, crowd.floors)
    zero = np.zeros(2, dtype=np.float32)
    seen = set()
    for _ in range(300):
        if st.status != "walking" or st.zone != "platform":
            break
        exp = plat if crowd.train.boarding_allowed else wait
        assert math.isclose(th(), exp.time_horizon, rel_tol=1e-6)
        seen.add(crowd.train.boarding_allowed)
        env.step(zero)
    assert seen == {True, False}


def test_waiting_agents_settle():
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=7)
    env.reset(seed=7)
    crowd = env.crowd
    zero = np.zeros(2, dtype=np.float32)
    speeds = []
    for _ in range(1000):
        env.step(zero)
        if crowd.train.state == "empty":
            v = [crowd._vel(st.aid) for st in crowd.agents if st.holding]
            if len(v) >= 5:
                speeds.append(float(np.mean(v)))
    assert len(speeds) > 25
    assert np.mean(speeds) < 0.1, np.mean(speeds)


def test_spawn_time_distribution():
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=8)
    crowd = env.crowd
    tc = crowd.train.cfg
    gap = tc["headway"] - sum(tc[k] for k in ("hold_closed", "alight_only", "open_time",
                                             "closed_before_depart", "move_time"))
    crowd.robot_cfg["spawn_time"] = "random"
    waits = []
    for _ in range(400):
        t, w = crowd._draw_spawn_time()
        assert math.isclose(t, tc["first_arrival"] + tc["headway"] - w)
        waits.append(w)
    waits = np.array(waits)
    assert waits.min() >= 0.0 and waits.max() <= gap
    assert abs(waits.mean() - gap / 2) < 0.1 * gap        # uniform
    crowd.robot_cfg["spawn_time"] = 12.0
    assert crowd._draw_spawn_time() == (12.0, None)


def test_closed_doors_are_a_wall():
    """With the doors shut or no train, nobody from the platform stands on the yellow line."""
    from orca_rl.environments.metro.crowd import WALKING
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=9)
    env.reset(seed=9)
    crowd = env.crowd
    edge = crowd.layout.yellow_y
    zero = np.zeros(2, dtype=np.float32)
    closed_steps = 0
    for _ in range(600):
        env.step(zero)
        if crowd.train.doors_open:
            continue
        closed_steps += 1
        for st in crowd.agents:
            if st.status != WALKING or (st.onboard == "alight" and st.idx == 0):
                continue
            assert crowd._pos(st.aid)[1] >= edge + st.radius - 1e-6, (st.kind, crowd.train.state)
    assert closed_steps > 100


# Fan, yellow line, platform state, elevator and guards

class TestStationElements:
    def test_fan(self):
        lay = build_layout()
        g = lay.geometry
        car = lay.cars[int(g["fan_car"]) - 1]
        flight1 = lay.zones["stair"][0]
        P_top = lay.platform[3]
        # The staircase starts fan_height above the platform
        assert math.isclose(flight1[1] - P_top, g["fan_height"], abs_tol=1e-6)
        # The fan is open along the whole car at the platform, and as wide as the stair at its top
        for x in np.linspace(car.x0 + 0.3, car.x1 - 0.3, 25):
            assert not _blocked(lay, (x, P_top + 0.05)), x
        assert _blocked(lay, (car.x0 - 0.3, P_top + 0.15))
        assert _blocked(lay, (car.x1 + 0.3, P_top + 0.15))
        y_top = flight1[1] - 0.05
        assert not _blocked(lay, ((flight1[0] + flight1[2]) / 2, y_top))
        assert _blocked(lay, (flight1[0] - 0.3, y_top)) and _blocked(lay, (flight1[2] + 0.3, y_top))

    def test_yellow_line_open_only_at_doors(self):
        lay = build_layout()
        g = lay.geometry
        y = lay.yellow_y - g["yellow_width"] / 2
        half = g["door_width"] / 2
        for door in lay.doors:
            assert not _blocked(lay, (door.x, y))
            assert not _blocked(lay, (door.x - half + 0.05, y))
        gaps = [(d.x - half - g["yellow_gap_margin"], d.x + half + g["yellow_gap_margin"])
                for d in lay.doors]
        x0, _, x1, _ = lay.platform
        for x in np.linspace(x0 + 0.1, x1 - 0.1, 400):
            if not any(a - 0.02 <= x <= b + 0.02 for a, b in gaps):
                assert _blocked(lay, (x, y)), x

    def test_elevator(self):
        lay = build_layout()
        g = lay.geometry
        car = lay.cars[int(g["elevator_car"]) - 1]
        cab = lay.elevator
        door = cab.doors[0]
        assert car.x0 < door.x < car.x1
        hall = lay.elevator_hall
        assert math.isclose(hall[2] - hall[0], g["elevator_entry_width"])
        assert math.isclose(hall[3] - lay.platform[3], g["elevator_entry_length"])
        assert cab.capacity == len(cab.spots) >= 8
        for s in cab.spots:
            assert not _blocked(lay, (s.x, s.y))
            assert _zone(lay, (s.x, s.y)) == "elevator"
        for path in (lay.elevator_up_path, lay.elevator_out_path):
            for p in path:
                assert not _blocked(lay, p), p
        assert _zone(lay, door.approach) == "elevator_hall"

    def test_guards_on_free_floor(self):
        lay = build_layout()
        assert len(lay.guards) == 2
        for gp, ap in zip(lay.guards, lay.guard_attend):
            assert min(_poly_dist(poly, gp) for poly in lay.obstacles) >= 0.3
            assert not _blocked(lay, ap) and _zone(lay, ap) == "platform"


def test_elevator_vehicle_labels():
    from orca_rl.environments.metro import train as T
    ev = T.Train(None, 0.2, name="ASCENSOR", defaults=T.DEFAULT_ELEVATOR)
    assert ev.cfg["alight_only"] == 5.0 and ev.cfg["capacity"] == 8
    assert ev.state == T.EMPTY and ev.label()[0].startswith("ASCENSOR EN")


@pytest.mark.slow
def test_station_v4_episode():
    """Platform state, stepping aside, elevator and guards over one episode."""
    from orca_rl.environments.metro.crowd import INSIDE, SETTLED
    from orca_rl.environments.metro.landing import LET_OUT
    from orca_rl.environments.metro.metro_station import MetroStationEnv
    env = MetroStationEnv(config_file=str(WORLD), render_mode=None, seed=11)
    env.crowd.cfg["guard_share"] = 0.25
    env.reset(seed=11)
    crowd, lay = env.crowd, env.layout
    assert env.agent_markers()[env.intelligent_agent_id] == "pin"
    assert sorted(v for v in env.agent_markers().values()) == ["guard", "guard", "pin"]
    guard_pos = dict(crowd.guard_positions())
    zero = np.zeros(2, dtype=np.float32)
    in_car_before = set()
    elev_boarded = set()
    consultants, let_out_steps = set(), 0
    for _ in range(900):
        let_out = crowd.platform.state == LET_OUT
        env.step(zero)
        for st in crowd.agents:
            if st.dest == "guard":
                consultants.add(st.aid)
            elif st.status == "parked":
                consultants.discard(st.aid)     # retired; the agent may come back as anyone
            if st.onboard == "elev_alight" and st.status in (INSIDE, SETTLED) \
                    and 0 <= st.car < crowd.cabin_idx:
                elev_boarded.add(st.aid)
        now_in = {st.aid for st in crowd.agents if st.kind in ("down", "robot")
                  and st.status in (INSIDE, SETTLED) and not st.onboard
                  and lay.car_containing(*crowd._pos(st.aid)) >= 0}
        if let_out and crowd.platform.state == LET_OUT:
            let_out_steps += 1
            assert not (now_in - in_car_before), "boarded while people were still alighting"
        in_car_before = now_in
        # Guards never move
        for aid, gp in guard_pos.items():
            q = crowd._pos(aid)
            assert math.hypot(q[0] - gp[0], q[1] - gp[1]) < 1e-6
        # Consultants never board the train
        for aid in consultants:
            st = crowd.agents[aid]
            if st.status != "parked":
                assert not (st.status in (INSIDE, SETTLED) and 0 <= st.car < crowd.cabin_idx)
    info = env._get_info()
    assert let_out_steps > 20
    assert info["make_way_moves"] > 0
    assert info["elevator_trips"] >= 3 and info["elevator_arrivals"] > 0
    assert info["retired_elevator"] >= 1
    assert elev_boarded, "nobody arriving by elevator boarded the train"
    assert info["guard_visits"] >= 1 and info["guard_left"] >= 1
    assert info["pool_exhausted"] == 0
