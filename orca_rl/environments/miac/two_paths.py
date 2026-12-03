from rvo2_rl.rl import ObsMode

from orca_rl.environments.base import RVOBaseEnv2


class RVOMiacTwoPathsV2(RVOBaseEnv2):
    """The robot chooses between two corridors with opposing crowds."""

    def __init__(self, config_file=None, render_mode="rgb_array", seed=None, step_mode='min_dist', use_lidar=True, use_obs_mask=True, mode=ObsMode.Cartesian):
        super().__init__(config_file=config_file,
                         render_mode=render_mode, seed=seed, step_mode=step_mode, use_lidar=use_lidar, use_obs_mask=use_obs_mask, mode=mode)

    def _get_obs(self):
        observation = self.engine.get_obs(0)
        return observation

    def is_done(self, agent_id=0):
        return self.engine.is_goal_reached(agent_id)

    def _get_info(self):
        return {
            "success": int(self.is_done(self.intelligent_agent_id))
        }
