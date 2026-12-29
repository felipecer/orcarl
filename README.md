# ORCA-RL

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

ORCA-RL is a lightweight 2D social-navigation platform for reinforcement learning. A robot learns to move through
crowds simulated with ORCA. The platform has a C++ core built on [RVO2](https://gamma.cs.unc.edu/RVO2/) and a
Gymnasium API compatible with libraries such as Stable-Baselines3. It includes five scenarios with four difficulty
levels each, a metro-station scenario, and six crowd behaviour profiles. New worlds are described in YAML.

## Quick start

Linux or WSL, Python 3.10 to 3.12 and a C++17 compiler:

```bash
git clone https://github.com/felipecer/orcarl.git
cd orcarl
python -m venv .venv && source .venv/bin/activate
pip install ".[train]"
python examples/run_env.py --env circle --policy orca --video videos/circle.mp4
```

The same `pip install` compiles the C++ engine and installs the Python package.

```python
import orca_rl

env = orca_rl.make("perp2", level=1, seed=0)
obs, info = env.reset()
done = truncated = False
while not (done or truncated):
    obs, reward, done, truncated, info = env.step(env.action_space.sample())
print(info["success"])
```

## Tutorials

1. [Setting up the environment](docs/01_installation.md)
2. [Training an agent with Stable-Baselines3](docs/02_training_sb3.md)

## Environment suite

| Name | Levels | Scenario |
|---|---|---|
| `circle` | 0-3 | Agents cross a circle to the opposite point |
| `incoming` | 0-3 | The robot walks against a crowd |
| `perp1` | 0-3 | The robot crosses a one-way flow |
| `perp2` | 0-3 | The robot crosses a two-way flow |
| `two_paths` | 0-3 | The robot chooses between two corridors |
| `metro` | 0 | The robot enters a metro station and boards a train |

### Circle

Agents are arranged evenly around a circle. Each agent’s goal is the position directly opposite its start on the circumference. They must coordinate to cross the center without collisions.

[![▶️ View Circle Environment Video](https://i.sstatic.net/Vp2cE.png)](https://youtube.com/shorts/YE2kNdFOf-w)

**Key Features**  
- **N-agents** on a circle  
- Goals on opposite points  
- Dense crossing at center  

### Incoming

A single “ego” agent must traverse a crowd moving in the opposite direction. All other agents have goals on the side the ego agent starts from, so they move head-on toward the ego.

[![▶️ View Incoming Environment Video](https://i.sstatic.net/Vp2cE.png)](https://youtube.com/shorts/OY2l7HwcXdU)

**Key Features**  
- One agent vs. oncoming crowd  
- Opposing-velocity interactions  
- Tests reactive collision avoidance  

### Perpendicular 1

Simulates a one-way street crossing. The ego agent needs to cross a perpendicularly moving crowd to reach its goal on the opposite sidewalk.

[![▶️ View Perpendicular 1 Environment Video](https://i.sstatic.net/Vp2cE.png)](https://youtube.com/shorts/wsN25D8eAqQ)

**Key Features**  
- Ego crosses a single-direction flow  
- Crowd moves orthogonally  
- Emulates pedestrian crosswalk  

### Perpendicular 2

Like Perpendicular 1, but the crowd moves in both directions (two-way street). The ego agent must find gaps in bidirectional traffic to cross.

[![▶️ View Perpendicular 2 Environment Video](https://i.sstatic.net/Vp2cE.png)](https://youtube.com/shorts/iEqD5o-MSsc)

**Key Features**  
- Bi-directional pedestrian flow  
- Increased gap-finding complexity  
- Tests planning under mixed traffic  

### Two Paths

The ego agent chooses between two parallel corridors leading to its goal. Each path has different crowd density. Other agents move against the ego’s direction.

[![▶️ View Two Paths Environment Video](https://i.sstatic.net/Vp2cE.png)](https://youtube.com/shorts/NoTI-r2x8ns)

**Key Features**  
- Choice between high-density vs. low-density path  
- Counter-flow agents in both corridors  
- Evaluates path-selection strategies

### Metro

The robot comes down a staircase into a metro station and boards a train among passengers who board, alight, wait on
the platform or leave. Trains and an elevator run a door cycle. The geometry, the crowd and the train timetable are set
in `orca_rl/simulator/worlds/metro/metro_level_0.yaml`.

**Key Features**  
- Crowd that enters, boards, alights and leaves during the episode  
- Train and elevator door cycles  
- Crowd tolerance that changes by zone  

## Interface

- **Action**: `[angle, speed]`, a deviation added to the velocity that points to the goal. The zero action follows ORCA.
- **Observation**: normalized step, vector to the goal, optional LiDAR (on by default in `two_paths`) and the nearest
  neighbours with a validity mask.
- **Reward**: -1 per step, a bonus for reaching the goal that grows with the time saved, and a distance-based term when the
  episode is truncated.

## Measuring ORCA's guarantee

ORCA guarantees a collision-free velocity when its linear program has a solution. In dense crowds it may have none, and
ORCA then uses the velocity that least violates the constraints. To count how often that happens in a scenario:

```bash
python examples/measure_orca.py --env circle --level 0 --episodes 100
```

In your own code, set `env.engine.record_orca_stats = True` and read `env.engine.orca_stats["lp2_infeasible"]` after each
step: a boolean array with one entry per agent. The motion is the same with the count on or off.

## Repository layout

| Path | Content |
|---|---|
| `engine/` | C++ engine: RVO2, RL extensions, ray casting and pybind11 bindings (module `rvo2_rl`) |
| `orca_rl/environments/` | Gymnasium environments |
| `orca_rl/simulator/` | Simulation engine, YAML models, behaviour profiles and worlds |
| `orca_rl/rendering/` | Pygame and text renderers |
| `examples/` | Run an episode, train an agent, measure ORCA's guarantee |
| `tests/` | Test suite (`pip install ".[dev]"`, then `pytest`) |

## Citation

If you use ORCA-RL in your work, please credit it:

```bibtex
@software{cerda_orcarl,
  author  = {Cerda, Felipe},
  title   = {{ORCA-RL}: a lightweight {2D} social-navigation platform for reinforcement learning},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/felipecer/orcarl}
}
```

## License

ORCA-RL is licensed under the [Apache License 2.0](LICENSE) and provided "as is", without warranties. Redistributions
must keep the [NOTICE](NOTICE) file. `engine/rvo2/` contains the RVO2 Library, Copyright 2008 University of North
Carolina at Chapel Hill, also under the [Apache License 2.0](engine/rvo2/LICENSE).
