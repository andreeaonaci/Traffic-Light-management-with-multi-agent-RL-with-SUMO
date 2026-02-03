import torch
import torch.nn as nn
from torch.distributions import Categorical
from typing import List


class Actor(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int],  # e.g. [512, 256, 256, 128]
        device: str = "cpu",
    ):
        super().__init__()
        self.device = torch.device(device)

        layers = []
        in_dim = state_dim

        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            in_dim = h

        layers.append(nn.Linear(in_dim, action_dim))

        self.net = nn.Sequential(*layers).to(self.device)

    def forward(self, states: torch.Tensor):
        states = states.to(self.device)
        logits = self.net(states)
        dist = Categorical(logits=logits)
        return dist, logits
