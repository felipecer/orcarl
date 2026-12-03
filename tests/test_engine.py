"""Tests for the compiled engine."""
import numpy as np
import pytest
from rvo2_rl.rl import ObsMode, RVO2RLWrapper
from rvo2_rl.rvo2 import Vector2


def build(**kwargs):
    wrapper = RVO2RLWrapper(**kwargs)
    for x in (-5.0, 5.0):
        wrapper.add_agent(Vector2(x, 0.0))
    wrapper.set_goals([Vector2(5.0, 0.0), Vector2(-5.0, 0.0)])
    wrapper.initialize()
    return wrapper


def test_agents_swap_places_without_collision():
    wrapper = build()
    sim = wrapper.get_simulator()
    closest = np.inf
    for _ in range(200):
        wrapper.set_preferred_velocities()
        wrapper.do_step()
        a, b = sim.get_agent_position(0), sim.get_agent_position(1)
        closest = min(closest, np.hypot(a.x() - b.x(), a.y() - b.y()))
    assert closest > 2 * 0.5 - 0.05
    assert wrapper.get_distance_to_goal(0, False) < 0.5
    assert wrapper.get_distance_to_goal(1, False) < 0.5


@pytest.mark.parametrize("mode", [ObsMode.Cartesian, ObsMode.Polar])
@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("lidar", [False, True])
def test_observation_matches_limits(mode, mask, lidar):
    wrapper = build(mode=mode, use_obs_mask=mask, use_lidar=lidar)
    limits = wrapper.get_observation_limits()
    assert wrapper.get_observation(0).shape == limits["low"].shape == limits["high"].shape
