"""Train a Stable-Baselines3 agent on an ORCA-RL environment.

    python examples/train_sb3.py --env circle --level 0 --algo PPO --timesteps 200000
"""
import argparse
import os

# One thread per process: the parallel environments already use the CPU cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import stable_baselines3 as sb3
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import SubprocVecEnv

import orca_rl


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="circle", choices=list(orca_rl.ENVIRONMENTS))
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--algo", default="PPO", choices=["PPO", "A2C", "SAC", "TD3", "DDPG"])
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", help="output model (default: models/<algo>_<env>_level_<level>)")
    args = parser.parse_args()

    vec_env = make_vec_env(orca_rl.make, n_envs=args.n_envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                           env_kwargs={"name": args.env, "level": args.level})
    algorithm = getattr(sb3, args.algo)
    model = algorithm("MlpPolicy", vec_env, verbose=1, seed=args.seed, device="cpu", tensorboard_log="runs")
    model.learn(total_timesteps=args.timesteps, tb_log_name=f"{args.algo}_{args.env}_level_{args.level}")

    path = args.save or f"models/{args.algo.lower()}_{args.env}_level_{args.level}"
    model.save(path)
    print(f"model saved to {path}.zip")

    mean, std = evaluate_policy(model, vec_env, n_eval_episodes=20)
    print(f"mean return over 20 episodes: {mean:.1f} +/- {std:.1f}")
    vec_env.close()


if __name__ == "__main__":
    main()
