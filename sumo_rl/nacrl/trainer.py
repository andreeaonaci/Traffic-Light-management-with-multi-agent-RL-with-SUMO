# trainer.py
import torch
import torch.nn.functional as F
from torch.optim import Adam

from .actor import Actor
from .critic import Critic
from .embedding import StateEmbedding
from .attention import AgentAttention
from .advantage import compute_gae
from .replay_buffer import MultiAgentReplayBuffer


class NACRLTrainer:
    def __init__(self, config, obs_dim, action_dim, num_agents, device=None):
        self.cfg = config
        self.device = torch.device(device or "cpu")
        self.num_agents = num_agents

        print(f"[INIT] Device: {self.device}")
        print(f"[INIT] Num agents: {num_agents}")
        print(f"[INIT] Obs dim: {obs_dim}, Action dim: {action_dim}")

        self.embedding = StateEmbedding(
            obs_dim,
            config.EMBED_HIDDEN_DIM,
            config.EMBED_DIM,
            device=self.device,
        )

        self.attention = AgentAttention(
            config.EMBED_DIM,
            device=self.device,
        )

        self.actor = Actor(
            config.EMBED_DIM,
            action_dim,
            config.ACTOR_HIDDEN_DIMS,
            device=self.device,
        )

        self.critic = Critic(
            config.EMBED_DIM,
            config.CRITIC_HIDDEN_DIMS,
            device=self.device,
        )

        self.actor_optim = Adam(self.actor.parameters(), lr=config.ACTOR_LR)
        self.critic_optim = Adam(self.critic.parameters(), lr=config.CRITIC_LR)
        self.embed_optim = Adam(
            list(self.embedding.parameters()) +
            list(self.attention.parameters()),
            lr=config.EMBED_LR,
        )

        self.buffer = MultiAgentReplayBuffer(
            max_size=config.BUFFER_SIZE,
            device=self.device,
        )

    def aggregate_neighbors(self, embeds, aid):
        neigh = self.neighbors.get(aid, [])
        if not neigh:
            return torch.zeros_like(embeds[aid])
        return torch.stack([embeds[n] for n in neigh]).mean(dim=0)


    def act(self, states):
        actions = {}
        log_probs = {}
        embeds = {}

        for aid, s in states.items():
            s = s.to(self.device)
            embeds[aid] = self.embedding(s.unsqueeze(0))
            # print(f"[ACT] Agent {aid} state shape: {s.shape}")

        for aid, h_i in embeds.items():
            others = [h for k, h in embeds.items() if k != aid]

            if others:
                h_others = torch.cat(others, dim=0).unsqueeze(0)
                alpha, h_i = self.attention(h_i, h_others)
                # print(f"[ATTN] Agent {aid} attention mean: {alpha.mean().item():.4f}")

            dist, logits = self.actor(embeds[aid])
            action = dist.sample()
            actions[aid] = action.item()
            log_probs[aid] = dist.log_prob(action)

            # print(f"[ACT] Agent {aid} action: {actions[aid]}")

        return actions, log_probs

    def store(self, agent_id, s, a, r, s_next, done):
        self.buffer.add(agent_id, s, a, r, s_next, done)
        
    def update(self):
        if self.buffer.size == 0:
            print("[UPDATE] Buffer empty, skipping update")
            return {}

        print("[UPDATE] Starting update step")
        losses = {}

        for aid, transitions in self.buffer.buffer.items():
            if len(transitions) == 0:
                continue

            states, actions, rewards, next_states, dones = zip(*transitions)

            s = torch.stack(states).to(self.device)
            s_next = torch.stack(next_states).to(self.device)

            a = torch.stack(actions).to(self.device).long().view(-1)
            r = torch.stack(rewards).to(self.device).view(-1, 1)
            d = torch.stack(dones).to(self.device).view(-1, 1)

            print(f"[UPDATE] Agent {aid} batch size: {s.shape[0]}")

            # embeddings
            h = self.embedding(s)
            h_next = self.embedding(s_next)

            # critic
            V = self.critic(h).view(-1, 1)
            with torch.no_grad():
                V_next = self.critic(h_next).view(-1, 1)

            # GAE
            advantages, returns = compute_gae(
                rewards=r,
                values=V,
                next_values=V_next,
                dones=d,
                gamma=self.cfg.GAMMA,
                lam=self.cfg.LAMBDA,
            )

            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            advantages = advantages.view(-1)

            # actor
            dist, _ = self.actor(h)
            log_probs = dist.log_prob(a)
            entropy = dist.entropy().mean()

            actor_loss = -(log_probs * advantages.detach()).mean()
            actor_loss -= self.cfg.ENTROPY_COEF * entropy

            critic_loss = torch.nn.functional.smooth_l1_loss(
                V, returns.detach(), beta=self.cfg.CRITIC_DELTA
            )

            total_loss = actor_loss + self.cfg.CRITIC_COEF * critic_loss

            print(
                f"[LOSS] Agent {aid} | "
                f"Actor: {actor_loss.item():.4f} | "
                f"Critic: {critic_loss.item():.4f} | "
                f"Entropy: {entropy.item():.4f}"
            )

            self.actor_optim.zero_grad()
            self.critic_optim.zero_grad()
            self.embed_optim.zero_grad()

            total_loss.backward()

            total_norm = torch.nn.utils.clip_grad_norm_(
                list(self.actor.parameters())
                + list(self.critic.parameters())
                + list(self.embedding.parameters()),
                self.cfg.MAX_GRAD_NORM,
            )

            print(f"[GRAD] Agent {aid} grad norm: {total_norm:.4f}")

            self.actor_optim.step()
            self.critic_optim.step()
            self.embed_optim.step()

            losses[aid] = {
                "actor_loss": actor_loss.item(),
                "critic_loss": critic_loss.item(),
                "entropy": entropy.item(),
                "value_mean": V.mean().item(),
            }

        self.buffer.clear()
        print("[UPDATE] Update finished\n")
        return losses
