"""Tests for the ORCA linear-program diagnostics."""
import math

import numpy as np
from rvo2_rl.rl import RVO2RLWrapper
from rvo2_rl.rvo2 import Vector2

import orca_rl


def surrounded_agent():
    """A nearly immobile agent with six neighbours closing in on it."""
    wrapper = RVO2RLWrapper(time_step=0.1)
    ring = [(math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)) for k in range(6)]
    wrapper.add_agent(Vector2(0.0, 0.0), 15.0, 10, 2.0, 2.0, 0.5, 0.05, Vector2(0.0, 0.0))
    for x, y in ring:
        wrapper.add_agent(Vector2(1.05 * x, 1.05 * y), 15.0, 10, 2.0, 2.0, 0.5, 1.0, Vector2(-x, -y))
    wrapper.set_goals([Vector2(0.0, 0.0)] + [Vector2(-x, -y) for x, y in ring])
    wrapper.initialize()
    return wrapper


def test_distant_agents_have_a_solution():
    wrapper = RVO2RLWrapper()
    for x in (-10.0, 10.0):
        wrapper.add_agent(Vector2(x, 0.0))
    wrapper.set_goals([Vector2(10.0, 0.0), Vector2(-10.0, 0.0)])
    wrapper.initialize()
    wrapper.set_preferred_velocities()
    stats = wrapper.do_step_with_stats()
    assert stats["lp2_infeasible"].tolist() == [False, False]


def test_surrounded_agent_has_no_solution():
    stats = surrounded_agent().do_step_with_stats()
    assert stats["lp2_infeasible"][0]
    assert not stats["infeasible_on_obstacle"][0]
    assert stats["num_agent_lines"][0] == 6


def test_count_does_not_change_the_motion():
    starts = np.random.default_rng(0).uniform(-4, 4, (40, 2))
    plain, counted = RVO2RLWrapper(time_step=0.1), RVO2RLWrapper(time_step=0.1)
    for wrapper in (plain, counted):
        for x, y in starts:
            wrapper.add_agent(Vector2(x, y))
        wrapper.set_goals([Vector2(-x, -y) for x, y in starts])
        wrapper.initialize()
    empty = 0
    for _ in range(100):
        # set_preferred_velocities() adds unseeded noise, so both runs get the same velocities here
        for wrapper in (plain, counted):
            sim = wrapper.get_simulator()
            for i, (x, y) in enumerate(starts):
                p = sim.get_agent_position(i)
                v = np.array([-x - p.x(), -y - p.y()])
                v /= max(np.linalg.norm(v), 1.0)
                wrapper.set_preferred_velocity(i, Vector2(*v))
        plain.do_step()
        empty += int(counted.do_step_with_stats()["lp2_infeasible"].sum())
        a, b = ([(p.x(), p.y()) for p in map(w.get_simulator().get_agent_position, range(40))] for w in (plain, counted))
        assert a == b
    assert empty > 0
    assert plain.get_step_count() == counted.get_step_count() == 100


def test_engine_records_only_when_asked():
    env = orca_rl.make("circle", 0, render_mode=None, seed=0)
    env.reset()
    env.step(np.zeros(2, dtype=np.float32))
    assert env.engine.orca_stats is None
    env.engine.record_orca_stats = True
    env.step(np.zeros(2, dtype=np.float32))
    assert len(env.engine.orca_stats["lp2_infeasible"]) == env.engine.sim.get_num_agents()
