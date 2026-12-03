"""Every shipped environment and level can be created, stepped and rendered."""
import os

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import orca_rl  # noqa: E402

ALL = [(name, level) for name, spec in orca_rl.ENVIRONMENTS.items() for level in spec[2]]


def test_catalogue():
    assert len(ALL) == 21
    with pytest.raises(ValueError):
        orca_rl.make("unknown")
    with pytest.raises(ValueError):
        orca_rl.make("circle", level=9)


@pytest.mark.parametrize("name,level", ALL)
def test_episode(name, level):
    env = orca_rl.make(name, level, seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    env.action_space.seed(0)
    for _ in range(1200):
        obs, reward, done, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(obs).all() and np.isfinite(reward)
        assert "success" in info
        if done or truncated:
            break
    assert done or truncated


@pytest.mark.parametrize("name", list(orca_rl.ENVIRONMENTS))
def test_render(name):
    env = orca_rl.make(name, render_mode="rgb_array", seed=0)
    env.reset(seed=0)
    env.step(np.zeros(2, dtype=np.float32))
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert frame.std() > 0
