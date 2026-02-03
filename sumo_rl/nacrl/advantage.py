import torch

def compute_gae(
    rewards,
    values,
    next_values,
    dones,
    gamma=0.99,
    lam=0.95,
    normalize=True,
):
    """
    Generalized Advantage Estimation (GAE).

    Args:
        rewards (torch.Tensor): shape [T, batch, 1]
        values (torch.Tensor): V(s_t), shape [T, batch, 1]
        next_values (torch.Tensor): V(s_{t+1}), shape [T, batch, 1]
        dones (torch.Tensor): terminal flags (0 or 1), shape [T, batch, 1]
        gamma (float): discount factor
        lam (float): GAE lambda
        normalize (bool): whether to normalize advantages

    Returns:
        advantages (torch.Tensor): shape [T, batch, 1]
        returns (torch.Tensor): shape [T, batch, 1]
    """
    T = rewards.size(0)
    advantages = torch.zeros_like(rewards)
    gae = 0.0

    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - dones[t]) - values[t]
        gae = delta + gamma * lam * (1.0 - dones[t]) * gae
        advantages[t] = gae

    returns = advantages + values

    if normalize:
        adv_mean = advantages.mean()
        adv_std = advantages.std(unbiased=False) + 1e-8
        advantages = (advantages - adv_mean) / adv_std

    return advantages, returns
