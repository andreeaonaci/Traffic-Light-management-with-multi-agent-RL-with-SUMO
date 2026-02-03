import torch
import torch.nn as nn
import torch.nn.functional as F


class AgentAttention(nn.Module):
    def __init__(self, embed_dim: int, device: str = "cpu"):
        super().__init__()
        self.embed_dim = embed_dim
        self.device = torch.device(device)
        self.scale = embed_dim ** 0.5

        self.to(self.device)

    def forward(self, h_i: torch.Tensor, h_others: torch.Tensor):
        h_i = h_i.to(self.device)
        h_others = h_others.to(self.device)

        query = h_i.unsqueeze(1)                              # [B, 1, D]
        keys = h_others                                      # [B, N-1, D]

        scores = torch.bmm(query, keys.transpose(1, 2))      # [B, 1, N-1]
        scores = scores.squeeze(1) / self.scale               # [B, N-1]

        alpha = F.softmax(scores, dim=-1)                     # [B, N-1]

        context = torch.bmm(alpha.unsqueeze(1), keys)         # [B, 1, D]
        context = context.squeeze(1)                          # [B, D]

        h_new = h_i + context                                 # [B, D]

        return alpha, h_new
