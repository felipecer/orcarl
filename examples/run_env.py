"""Run one episode of an environment, optionally saving it as a video.

    python examples/run_env.py --env circle --level 0 --policy orca --video videos/circle.mp4
"""
import argparse
import os
from pathlib import Path

import numpy as np

import orca_rl


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="circle", choices=list(orca_rl.ENVIRONMENTS))
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--policy", default="orca", choices=["orca", "random"],
                        help="orca: zero action, the agent follows ORCA; random: random actions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", action="store_true", help="open a window")
    parser.add_argument("--video", help="output .mp4 file")
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    if args.show and args.video:
        parser.error("use either --show or --video")

    if args.video:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    render_mode = "human" if args.show else "rgb_array" if args.video else None
    env = orca_rl.make(args.env, args.level, render_mode=render_mode, seed=args.seed)
    env.action_space.seed(args.seed)

    frames = []
    env.reset(seed=args.seed)
    total, steps, done, truncated = 0.0, 0, False, False
    while not (done or truncated):
        action = np.zeros(2, dtype=np.float32) if args.policy == "orca" else env.action_space.sample()
        _, reward, done, truncated, info = env.step(action)
        total += reward
        steps += 1
        if render_mode:
            frame = env.render()
            if args.video:
                frames.append(frame.copy())

    print(f"steps: {steps}  success: {bool(info['success'])}  return: {total:.1f}")
    if args.video:
        import imageio

        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=args.fps, macro_block_size=1)
        print(f"video saved to {args.video}")


if __name__ == "__main__":
    main()
