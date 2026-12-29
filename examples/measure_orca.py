"""Count how often ORCA finds no velocity that satisfies all its constraints.

The robot follows ORCA. Crowd behaviours are drawn again every 20 episodes.

    python examples/measure_orca.py --env circle --level 0 --episodes 100
"""
import argparse

import numpy as np

import orca_rl

EPISODES_PER_CROWD = 20


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="circle", choices=[e for e in orca_rl.ENVIRONMENTS if e != "metro"])
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    crowd_empty = crowd_total = robot_empty = robot_total = 0
    for episode in range(args.episodes):
        if episode % EPISODES_PER_CROWD == 0:
            env = orca_rl.make(args.env, args.level, render_mode=None)
            env.engine.record_orca_stats = True
            robot = env.intelligent_agent_id
        env.reset()
        done = truncated = False
        while not (done or truncated):
            _, _, done, truncated, _ = env.step(np.zeros(2, dtype=np.float32))
            empty = env.engine.orca_stats["lp2_infeasible"]
            robot_empty += int(empty[robot])
            robot_total += 1
            crowd_empty += int(empty.sum()) - int(empty[robot])
            crowd_total += len(empty) - 1

    print(f"{args.env} level {args.level}, {args.episodes} episodes")
    print("linear programs with no solution:")
    print(f"  crowd: {100 * crowd_empty / crowd_total:.1f}% of {crowd_total}")
    print(f"  robot: {100 * robot_empty / robot_total:.1f}% of {robot_total}")


if __name__ == "__main__":
    main()
