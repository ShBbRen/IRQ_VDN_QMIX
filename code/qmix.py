import copy, os
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from utils.algo_utils import EpsilonGreedyActionSelector, RunningMeanStd, EpisodeBatch

device = th.device("cuda" if th.cuda.is_available() else "cpu")


class Critic(nn.Module):
	def __init__(self, obs_dim, action_dim):
		super(Critic, self).__init__()

		self.l1 = nn.Linear(obs_dim, 128)
		self.l2 = nn.Linear(128, 128)
		self.l3 = nn.Linear(128, action_dim)

	def forward(self, obs):
		q = F.relu(self.l1(obs))
		q = F.relu(self.l2(q))
		return self.l3(q)

class QMixer(nn.Module):
	def __init__(self, args):
		super(QMixer, self).__init__()

		self.args = args
		self.n_agents = args.n_agents
		self.state_dim = int(np.prod(args.state_shape))
			
		self.embed_dim = 32

		self.hyper_w_1 = nn.Linear(self.state_dim, self.embed_dim * self.n_agents)
		self.hyper_w_final = nn.Linear(self.state_dim, self.embed_dim)

		# State dependent bias for hidden layer
		self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

		# V(s) instead of a bias for the last layers
		self.V = nn.Sequential(
			nn.Linear(self.state_dim, self.embed_dim),
			nn.ReLU(),
			nn.Linear(self.embed_dim, 1),
		)

	def forward(self, agent_qs, states):
		bs = agent_qs.size(0)
		states = states.reshape(-1, self.state_dim)
		agent_qs = agent_qs.reshape(-1, 1, self.n_agents)

		# First layer
		w1 = th.abs(self.hyper_w_1(states))
		b1 = self.hyper_b_1(states)
		w1 = w1.view(-1, self.n_agents, self.embed_dim)
		b1 = b1.view(-1, 1, self.embed_dim)
		hidden = F.elu(th.bmm(agent_qs, w1) + b1)
		# Second layer
		w_final = th.abs(self.hyper_w_final(states))
		w_final = w_final.view(-1, self.embed_dim, 1)
		# State-dependent bias
		v = self.V(states).view(-1, 1, 1)
		# Compute final output
		y = th.bmm(hidden, w_final) + v
		# Reshape and return
		q_tot = y.view(bs, -1, 1)
		return q_tot

class QMIX(object):
	def __init__(self, args, obs_dim, action_dim, logger):
		self.args = args
		self.obs_dim = obs_dim
		self.action_dim = action_dim
		self.logger = logger

		self.lr = args.lr 
		self.n_agents = args.n_agents
		self.gamma = self.args.gamma
		
		
		self.critic = Critic(obs_dim, action_dim).to(device)
		self.critic_target = copy.deepcopy(self.critic)
		self.mixer = QMixer(self.args).to(device)
		self.mixer_target = copy.deepcopy(self.mixer)
		self.params = list(self.critic.parameters()) + list(self.mixer.parameters())

		self.critic_optimizer = th.optim.Adam(self.params, lr=self.lr)

		self.action_selector = EpsilonGreedyActionSelector(self.args)

		rew_shape = (self.n_agents,)
		self.rew_ms = RunningMeanStd(shape=rew_shape, device=device)
		self.training_steps = 0
		self.last_target_update_step = 0
		self.log_stats_t = -self.args.learner_log_interval - 1

	def build_obs(self, batch, t):
		bs = batch.batch_size
		obs = []
		obs.append(batch["obs"][:, t])  # b1av
		obs.append(th.eye(self.n_agents, device=device).unsqueeze(0).expand(bs, -1, -1))
		obs = th.cat([x.reshape(bs*self.n_agents, -1) for x in obs], dim=1)
		return obs

	def select_actions(self, batch, t_ep, t_env, test_mode = False):
		avail_actions = batch["avail_actions"][:, t_ep]
		obs = self.build_obs(batch, t_ep).to(device)
		q = self.critic(obs).reshape(batch.batch_size, self.n_agents, -1)
		chosen_actions = self.action_selector.select_action(q, avail_actions, t_env, test_mode=test_mode)
		return chosen_actions

	def train(self, batch: EpisodeBatch, t_env: int):
		# NOTE: 
		# 1. use these quantity to update your q network
		# 2. agents share network param, distinguished by agent-id concatenated to their obs 
		batch_size = batch.batch_size
		ts = batch.max_seq_length
		rewards = batch["reward"][:, :-1]
		self.rew_ms.update(rewards)
		rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var) # batch_size, episode_length, n_agents, 1
		actions = batch["actions"][:, :-1] # batch_size, episode_length, n_agents, action_dim
		terminated = batch["terminated"][:, :-1].float() # batch_size, episode_length, n_agents, 1
		mask = batch["filled"][:, :-1].float() # batch_size, episode_length, n_agents, 1
		mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1]) # batch_size, episode_length, n_agents, 1

		q_out, target_q_out = [], []
		for t in range(batch.max_seq_length):
			obs = self.build_obs(batch, t=t)
			q_out.append(self.critic(obs).reshape(batch_size, self.n_agents, -1))
			target_q_out.append(self.critic_target(obs).reshape(batch_size, self.n_agents, -1))
		q_out = th.stack(q_out, dim=1)  # batch_size, episode_length, n_agents, action_dim
		target_q_out = th.stack(target_q_out, dim=1).detach()  # batch_size, episode_length, n_agents, action_dim
		
		# 作业代码开始   
		chosen_action_qvals = th.gather(q_out[:, :-1], dim=3, index=actions).squeeze(3)

		mac_out_tp1 = q_out.clone().detach()[:, 1:]
		target_q_out = target_q_out[:, 1:]
		target_avail_actions = batch["avail_actions"][:, 1:]
		ignore_action_tp1 = (target_avail_actions == 0) & (mask == 1).unsqueeze(-1)
		mac_out_tp1[ignore_action_tp1] = -float("inf")
		target_q_out[ignore_action_tp1] = -float("inf")
		cur_max_actions = mac_out_tp1.argmax(dim=3, keepdim=True)
		target_max_qvals = th.gather(target_q_out, 3, cur_max_actions).squeeze(3)
		assert target_max_qvals.min().item() != -float("inf")

		states = batch["state"]
		chosen_q_tot = self.mixer(chosen_action_qvals, states[:, :-1])
		target_q_tot = self.mixer_target(target_max_qvals, states[:, 1:]).detach()
		reward_tot = rewards.sum(dim=2, keepdim=True)

		targets = reward_tot + self.gamma * (1 - terminated) * target_q_tot
		td_error = chosen_q_tot - targets.detach()
		masked_td_error = td_error * mask
		loss = (masked_td_error ** 2).sum() / mask.sum()
		# 作业代码结束

		# NOTE:
		# you should calculate the q-learning loss and stroe it into 'loss'
		self.critic_optimizer.zero_grad()
		loss.backward()
		grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip)
		self.critic_optimizer.step()

		# Update the frozen target models
		self.training_steps += 1

		if ((self.training_steps - self.last_target_update_step)>= self.args.target_update_interval):
			self.critic_target.load_state_dict(self.critic.state_dict())
			self.mixer_target.load_state_dict(self.mixer.state_dict())

			self.last_target_update_step = self.training_steps

		if t_env - self.log_stats_t >= self.args.learner_log_interval:
			self.logger.log_stat("loss", loss.item(), t_env)
			self.logger.log_stat("grad_norm", grad_norm.item(), t_env)

			self.log_stats_t = t_env


	def save(self, dirname):
		th.save(self.critic.state_dict(), os.path.join(dirname, "critic.pth"))
		th.save(self.mixer.state_dict(), os.path.join(dirname, "mixer.pth"))
		th.save(self.critic_optimizer.state_dict(), os.path.join(dirname, "critic_optimizer.pth"))

	def load(self, dirname):
		self.critic.load_state_dict(th.load(os.path.join(dirname, "critic.pth")))
		self.mixer.load_state_dict(th.load(os.path.join(dirname, "mixer.pth")))
		self.critic_optimizer.load_state_dict(th.load(os.path.join(dirname, "critic_optimizer.pth")))
		self.critic_target = copy.deepcopy(self.critic)
		self.mixer_target = copy.deepcopy(self.mixer)


		
