"""Generalized advantage estimates with distinct bootstrap and episode-boundary masks."""
import torch


@torch.no_grad()
def generalized_advantage(rewards, values, next_values, terminated, boundaries, gamma, gae_lambda):
    """All arrays are (time, agent-stream). Truncations bootstrap but stop recurrence.

    ``boundaries`` includes both termination and truncation. ``terminated`` excludes
    time limits. ``next_values`` must use final observations before any reset.
    """
    if not (rewards.shape == values.shape == next_values.shape == terminated.shape == boundaries.shape):
        raise ValueError('GAE tensor shapes must match')
    if rewards.ndim != 2 or not (0 <= gamma <= 1 and 0 <= gae_lambda <= 1):
        raise ValueError('GAE expects time-by-stream tensors and discounts in [0,1]')
    if gamma == 0:
        return rewards-values, rewards.clone()
    delta = rewards + gamma*next_values*(~terminated).to(values.dtype) - values
    advantages = torch.empty_like(delta)
    carry = torch.zeros_like(delta[0])
    for t in range(len(delta)-1,-1,-1):
        carry = delta[t] + gamma*gae_lambda*(~boundaries[t]).to(values.dtype)*carry
        advantages[t] = carry
    return advantages, advantages+values
