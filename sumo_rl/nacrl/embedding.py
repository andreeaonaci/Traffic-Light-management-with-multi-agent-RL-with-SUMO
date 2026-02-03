import torch
import torch.nn as nn


class StateEmbedding(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        embed_dim: int,
        device: str = "cpu",
    ):
        super().__init__()
        self.device = torch.device(device)

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

        self.to(self.device)

    def forward(self, s_i: torch.Tensor) -> torch.Tensor:
        return self.net(s_i.to(self.device))
