from importlib import import_module
from pathlib import Path

WORLDS_DIR = Path(__file__).resolve().parents[1] / "simulator" / "worlds"

ENVIRONMENTS = {
    "circle": ("orca_rl.environments.miac.circle", "RVOMiacCircleV2", (0, 1, 2, 3),
               "miac/circle/circle_level_{level}.yaml"),
    "incoming": ("orca_rl.environments.miac.incoming", "RVOMiacIncoming2", (0, 1, 2, 3),
                 "miac/incoming/incoming_level_{level}.yaml"),
    "perp1": ("orca_rl.environments.miac.perp1", "RVOMiacPerp1V2", (0, 1, 2, 3),
              "miac/perp1/perp1_level_{level}.yaml"),
    "perp2": ("orca_rl.environments.miac.perp2", "RVOMiacPerp2V2", (0, 1, 2, 3),
              "miac/perp2/perp2_level_{level}.yaml"),
    "two_paths": ("orca_rl.environments.miac.two_paths", "RVOMiacTwoPathsV2", (0, 1, 2, 3),
                  "miac/two_paths/two_paths_level_{level}.yaml"),
    "metro": ("orca_rl.environments.metro.metro_station", "MetroStationEnv", (0,),
              "metro/metro_level_{level}.yaml"),
}


def world_file(name, level=0):
    """Path of the YAML world shipped for an environment and level."""
    if name not in ENVIRONMENTS:
        raise ValueError(f"Unknown environment '{name}'. Available: {list(ENVIRONMENTS)}")
    levels, pattern = ENVIRONMENTS[name][2:]
    if level not in levels:
        raise ValueError(f"Invalid level {level} for '{name}'. Available: {list(levels)}")
    return WORLDS_DIR / pattern.format(level=level)


def make(name, level=0, render_mode=None, config_file=None, **kwargs):
    """Create an environment by name.

    :param name: one of ``ENVIRONMENTS``
    :param level: difficulty level (0-3; ``metro`` only has level 0)
    :param render_mode: ``None``, ``"human"``, ``"rgb_array"`` or ``"ansi"``
    :param config_file: custom world YAML, instead of the one shipped for ``level``
    :param kwargs: passed to the environment class (``seed``, ``use_lidar``,
        ``use_obs_mask``, ``step_mode``, ``mode``)
    """
    path = config_file or world_file(name, level)
    module, cls = ENVIRONMENTS[name][:2]
    return getattr(import_module(module), cls)(config_file=str(path), render_mode=render_mode, **kwargs)
