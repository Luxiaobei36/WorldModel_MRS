from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal


class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

    def forward(self, obs):
        mean = self.net(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std


class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, state):
        return self.net(state).squeeze(-1)


class MAPPOTrainer:
    """
    Lightweight MAPPO for this warehouse simulator.

    Centralized training: critic receives the full global observation.
    Decentralized execution: the shared actor receives one agent's local observation.
    """

    def __init__(
        self,
        env,
        seed=42,
        rollout_steps=256,
        update_epochs=4,
        gamma=0.97,
        gae_lambda=0.92,
        clip_range=0.2,
        lr=3e-4,
        device="cpu",
        checkpoint_path=None,
    ):
        self.env = env
        self.num_agents = len(env.agents)
        self.local_obs_dim = env.observation_space.shape[0] // self.num_agents
        self.action_dim = env.action_space.shape[1]
        self.state_dim = env.observation_space.shape[0]
        self.rollout_steps = rollout_steps
        self.update_epochs = update_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.device = torch.device(device)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.loaded_checkpoint_path = None

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.actor = Actor(self.local_obs_dim, self.action_dim).to(self.device)
        self.critic = Critic(self.state_dim).to(self.device)
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=lr,
        )
        self._load()

    def learn(self, total_timesteps, save_on_finish=True):
        obs, _ = self.env.reset()
        collected = 0
        while collected < total_timesteps:
            batch = self._collect_rollout(obs, min(self.rollout_steps, total_timesteps - collected))
            obs = batch.pop("last_obs")
            self._update(batch)
            collected += len(batch["rewards"])
        if save_on_finish:
            self.save()

    def act(self, obs, deterministic=True):
        per_agent_obs = self._split_obs(obs)
        per_agent_t = torch.as_tensor(per_agent_obs, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            mean, std = self.actor(per_agent_t)
            if deterministic:
                action_t = mean
            else:
                action_t = Normal(mean, std).sample()
        action = action_t.cpu().numpy()
        return np.clip(action, self.env.action_space.low, self.env.action_space.high)

    def _collect_rollout(self, obs, steps):
        states = []
        local_obs = []
        actions = []
        log_probs = []
        values = []
        rewards = []
        dones = []

        for _ in range(steps):
            state_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            per_agent_obs = self._split_obs(obs)
            per_agent_t = torch.as_tensor(per_agent_obs, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                mean, std = self.actor(per_agent_t)
                dist = Normal(mean, std)
                action_t = dist.sample()
                log_prob_t = dist.log_prob(action_t).sum(-1).sum()
                value_t = self.critic(state_t.unsqueeze(0)).squeeze(0)

            action = action_t.cpu().numpy()
            action = np.clip(action, self.env.action_space.low, self.env.action_space.high)
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = bool(terminated or truncated)

            states.append(obs)
            local_obs.append(per_agent_obs)
            actions.append(action)
            log_probs.append(float(log_prob_t.cpu()))
            values.append(float(value_t.cpu()))
            rewards.append(float(reward))
            dones.append(done)

            obs = next_obs
            if done:
                obs, _ = self.env.reset()

        with torch.no_grad():
            last_value = float(self.critic(torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)).cpu())

        returns, advantages = self._compute_gae(rewards, values, dones, last_value)
        return {
            "states": np.asarray(states, dtype=np.float32),
            "local_obs": np.asarray(local_obs, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "old_log_probs": np.asarray(log_probs, dtype=np.float32),
            "returns": returns.astype(np.float32),
            "advantages": advantages.astype(np.float32),
            "rewards": rewards,
            "last_obs": obs,
        }

    def _compute_gae(self, rewards, values, dones, last_value):
        advantages = np.zeros(len(rewards), dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(len(rewards))):
            next_non_terminal = 0.0 if dones[t] else 1.0
            next_value = last_value if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + np.asarray(values, dtype=np.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return returns, advantages

    def _update(self, batch):
        states = torch.as_tensor(batch["states"], dtype=torch.float32, device=self.device)
        local_obs = torch.as_tensor(batch["local_obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.float32, device=self.device)
        old_log_probs = torch.as_tensor(batch["old_log_probs"], dtype=torch.float32, device=self.device)
        returns = torch.as_tensor(batch["returns"], dtype=torch.float32, device=self.device)
        advantages = torch.as_tensor(batch["advantages"], dtype=torch.float32, device=self.device)

        flat_obs = local_obs.reshape(-1, self.local_obs_dim)
        flat_actions = actions.reshape(-1, self.action_dim)

        for _ in range(self.update_epochs):
            mean, std = self.actor(flat_obs)
            dist = Normal(mean, std)
            per_agent_log_probs = dist.log_prob(flat_actions).sum(-1).reshape(-1, self.num_agents)
            new_log_probs = per_agent_log_probs.sum(-1)
            entropy = dist.entropy().sum(-1).mean()

            ratio = torch.exp(new_log_probs - old_log_probs)
            unclipped = ratio * advantages
            clipped = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * advantages
            actor_loss = -torch.min(unclipped, clipped).mean()

            values = self.critic(states)
            critic_loss = 0.5 * (returns - values).pow(2).mean()

            loss = actor_loss + critic_loss - 0.01 * entropy
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 0.5)
            self.optimizer.step()

    def _split_obs(self, obs):
        return np.asarray(obs, dtype=np.float32).reshape(self.num_agents, self.local_obs_dim)

    def save(self, checkpoint_path=None):
        target_path = Path(checkpoint_path) if checkpoint_path else self.checkpoint_path
        if not target_path:
            return
        target_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "local_obs_dim": self.local_obs_dim,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "num_agents": self.num_agents,
        }, target_path)

    def _load(self):
        if not self.checkpoint_path:
            return
        load_path = self.checkpoint_path
        if not load_path.exists():
            final_path = load_path.with_name(f"{load_path.stem}_final{load_path.suffix or '.pt'}")
            load_path = final_path if final_path.exists() else load_path
        if not load_path.exists():
            return
        try:
            checkpoint = torch.load(load_path, map_location=self.device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(load_path, map_location=self.device)
        if (
            checkpoint.get("local_obs_dim") != self.local_obs_dim
            or checkpoint.get("state_dim") != self.state_dim
            or checkpoint.get("action_dim") != self.action_dim
            or checkpoint.get("num_agents") != self.num_agents
        ):
            return
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.loaded_checkpoint_path = str(load_path)
