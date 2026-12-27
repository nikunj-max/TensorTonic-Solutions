import torch


def grpo_group_advantages(
    rewards: torch.Tensor,
    group_ids: torch.Tensor,
    epsilon: float = 1e-8,
) -> dict[str, torch.Tensor | int]:
    device = rewards.device
    dtype = rewards.dtype

    if rewards.numel() == 0:
        return {
            "advantages": torch.empty(rewards.shape, dtype=dtype, device=device),
            "active_group_mask": torch.empty((0,), dtype=torch.bool, device=device),
            "active_group_count": 0,
        }

    num_groups = int(group_ids.max().item()) + 1
    compute_dtype = torch.float64 if device.type != "mps" else torch.float32
    eps = (
        epsilon.to(dtype=compute_dtype, device=device)
        if isinstance(epsilon, torch.Tensor)
        else float(epsilon)
    )

    advantages = torch.zeros(rewards.shape, dtype=dtype, device=device)
    active_group_mask = torch.zeros((num_groups,), dtype=torch.bool, device=device)

    for g in range(num_groups):
        mask = group_ids == g
        group_rewards = rewards[mask]

        if group_rewards.numel() == 0 or torch.all(group_rewards == group_rewards[0]):
            continue

        x = group_rewards.to(dtype=compute_dtype)
        scale = x.abs().max()

        if scale > 1e150 or scale < 1e-150:
            x_scaled = x / scale
            shifted = x_scaled - x_scaled[0]
            centered = shifted - shifted.mean()
            d_max = centered.abs().max()
            if d_max == 0:
                continue
            std_scaled = d_max * torch.sqrt(torch.mean((centered / d_max) ** 2))
            group_adv = centered / (std_scaled + eps / scale)
        else:
            shifted = x - x[0]
            centered = shifted - shifted.mean()
            d_max = centered.abs().max()
            if d_max == 0:
                continue
            std = d_max * torch.sqrt(torch.mean((centered / d_max) ** 2))
            group_adv = centered / (std + eps)

        advantages[mask] = group_adv.to(dtype=dtype)
        active_group_mask[g] = True

    return {
        "advantages": advantages,
        "active_group_mask": active_group_mask,
        "active_group_count": int(active_group_mask.sum().item()),
    }