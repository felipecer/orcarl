# Training an agent with Stable-Baselines3

This tutorial trains an agent, follows its progress, evaluates it and records a video. It assumes the installation from
[the first tutorial](01_installation.md) with the `train` extra.

## 1. Train from the command line

```bash
python examples/train_sb3.py --env circle --level 0 --algo PPO --timesteps 200000
```

The script runs four environments in parallel, saves the model to `models/ppo_circle_level_0.zip` and evaluates it over 20
episodes. `--env`, `--level`, `--algo` (`PPO`, `A2C`, `SAC`, `TD3`, `DDPG`), `--timesteps`, `--n-envs` and `--seed` change
the run. For example:

```bash
python examples/train_sb3.py --env perp1 --level 0 --algo SAC --timesteps 100000
```

Runs with the same seed are similar, not identical: the engine adds a tiny random perturbation to the preferred velocities,
as RVO2 recommends to break symmetries.

Two hundred thousand steps are a starting point. Harder scenarios and levels need longer training.

## 2. Follow the training

In another terminal:

```bash
tensorboard --logdir runs
```

Open http://localhost:6006 and look at `rollout/ep_rew_mean` (return) and `rollout/ep_len_mean` (episode length).

## 3. Train from Python

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

import orca_rl

vec_env = make_vec_env(orca_rl.make, n_envs=4, seed=0, env_kwargs={"name": "circle", "level": 0})
model = PPO("MlpPolicy", vec_env, verbose=1, device="cpu")
model.learn(total_timesteps=200_000)
model.save("models/my_agent")
```

`env_kwargs` also takes the options of the environment:

| Option | Meaning |
|---|---|
| `use_lidar` | Adds LiDAR readings to the observation (on by default in `two_paths`) |
| `use_obs_mask` | Adds a validity mask to the observed neighbours (on by default) |
| `mode` | `ObsMode.Cartesian` (default) or `ObsMode.Polar` neighbour velocities, from `rvo2_rl.rl` |
| `step_mode` | `"min_dist"` (default): the action deviates from the velocity towards the goal; `"naive"`: the action is the velocity |
| `config_file` | Path of a custom world YAML |

## 4. Evaluate and record a video

```python
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"  # render without a window

import imageio
from stable_baselines3 import PPO

import orca_rl

model = PPO.load("models/ppo_circle_level_0", device="cpu")

env = orca_rl.make("circle", level=0, render_mode="rgb_array", seed=1)
obs, info = env.reset()
frames, done, truncated = [], False, False
while not (done or truncated):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    frames.append(env.render().copy())

print("success:", bool(info["success"]))
imageio.mimsave("circle_agent.mp4", frames, fps=10, macro_block_size=1)
```

## 5. Use your own world

Worlds are YAML files in `orca_rl/simulator/worlds/`. Copy one, change the agents, behaviours or obstacles, and pass its
path:

```python
env = orca_rl.make("circle", config_file="my_circle.yaml")
```

To train in the metro station, copy `metro_level_0.yaml` and set `on_robot_settled: true` under `termination`, so that the
episode ends when the robot boards:

```python
vec_env = make_vec_env(orca_rl.make, n_envs=4,
                       env_kwargs={"name": "metro", "config_file": "my_metro.yaml", "use_lidar": True})
```
