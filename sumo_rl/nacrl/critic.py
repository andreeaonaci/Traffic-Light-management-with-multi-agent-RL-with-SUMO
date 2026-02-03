import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class Critic(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dims: List[int],  # e.g. [512, 256, 256, 128]
        device: str = "cpu",
    ):
        super().__init__()
        self.device = torch.device(device)

        layers = []
        in_dim = embedding_dim

        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            in_dim = h

        layers.append(nn.Linear(in_dim, 1))

        self.net = nn.Sequential(*layers).to(self.device)

    def forward(self, h: torch.Tensor):
        h = h.to(self.device)
        return self.net(h)


    def critic_loss(target: torch.Tensor, value: torch.Tensor, delta: float = 1.0):
        return F.smooth_l1_loss(value, target, beta=delta)
