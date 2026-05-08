from pettingzoo.mpe import simple_spread_v3
from gymnasium.spaces import Tuple, flatdim
import numpy as np

class SimpleSpread():
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 5,
    }

    def __init__(self, seed, num_agents=3, episode_time_limit=25):
        self.episode_limit = episode_time_limit
        self.num_agents = num_agents
        self._env = simple_spread_v3.parallel_env(N=self.num_agents, max_cycles=self.episode_limit)
        self._env.reset(seed)
        self.n_agents = self._env.num_agents
        self.last_obs = None

        self.action_space = Tuple(
            tuple([self._env.action_spaces[k] for k in self._env.agents])
        )
        self.observation_space = Tuple(
            tuple([self._env.observation_spaces[k] for k in self._env.agents])
        )

        self.longest_action_space = max(self.action_space, key=lambda x: x.n)
        self.longest_observation_space = max(
            self.observation_space, key=lambda x: x.shape
        )

    def reset(self, *args, **kwargs):
        obs, info = self._env.reset(*args, **kwargs)
        obs = [obs[k] for k in self._env.agents]
        self.last_obs = obs
        self._obs = obs
        return obs, info

    def render(self, mode="human"):
        return self._env.render(mode)

    def step(self, actions):
        dict_actions = {}
        for agent, action in zip(self._env.agents, actions):
            dict_actions[agent] = action.item()
        observations, rewards, dones, truncated, infos = self._env.step(dict_actions)
    
        obs = [observations[k] for k in self._env.agents]
        rewards = [rewards[k] for k in self._env.agents]
        done = all([dones[k] for k in self._env.agents])
        truncated = all([truncated[k] for k in self._env.agents])
        info = {
            f"{k}_{key}": value
            for k in self._env.agents
            for key, value in infos[k].items()
        }
        if done:
            # empty obs and rewards for PZ environments on terminated episode
            assert len(obs) == 0
            assert len(rewards) == 0
            obs = self.last_obs
            rewards = [0] * len(obs)
        else:
            self.last_obs = obs
        
        self._obs = obs
        return obs, rewards, done, truncated, info

    def close(self):
        return self._env.close()
    
    def get_env_info(self):
        env_info = {
            "state_shape": self.get_state_size(),
            "obs_shape": self.get_obs_size(),
            "n_actions": flatdim(self.longest_action_space),
            "n_agents": self.n_agents,
            "episode_limit": self.episode_limit,
        }
        return env_info


    def get_avail_actions(self):
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_agent = self.get_avail_agent_actions(agent_id)
            avail_actions.append(avail_agent)
        return avail_actions

    def get_avail_agent_actions(self, agent_id):
        """Returns the available actions for agent_id"""
        valid = flatdim(self.action_space[agent_id]) * [1]
        invalid = [0] * (self.longest_action_space.n - len(valid))
        return valid + invalid

    def get_obs_size(self):
        """Returns the shape of the observation"""
        return flatdim(self.longest_observation_space)

    def get_state_size(self):
        """Returns the shape of the state"""
        if hasattr(self._env.unwrapped, "state_size"):
            return self._env.unwrapped.state_size
        return self.n_agents * flatdim(self.longest_observation_space)

    def get_obs(self):
        return self._obs
    
    def get_state(self):
        return np.concatenate(self._obs, axis=0).astype(np.float32)