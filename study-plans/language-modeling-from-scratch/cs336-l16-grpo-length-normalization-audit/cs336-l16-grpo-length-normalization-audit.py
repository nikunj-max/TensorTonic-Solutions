import torch


def grpo_length_normalization_audit(
    token_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
) -> dict:
    """
    Returns a dict: sequence_summed and token_averaged (tensors), magnitude_ratio (scalar tensor).
    """
    dtype = token_log_probs.dtype
    device = token_log_probs.device

    zero = torch.zeros((), dtype=dtype, device=device)
    one = torch.ones((), dtype=dtype, device=device)

    has_tokens = token_mask.any(dim=1)
    token_counts = token_mask.sum(dim=1).to(dtype=dtype, device=device)

    masked_log_probs = torch.where(token_mask, token_log_probs, zero)
    sequence_summed = torch.where(
        has_tokens,
        advantages * masked_log_probs.sum(dim=1),
        zero,
    )

    safe_counts = torch.where(has_tokens, token_counts, one)
    token_averaged = torch.where(has_tokens, sequence_summed / safe_counts, zero)

    sum_magnitude = sequence_summed.abs().sum()
    avg_magnitude = token_averaged.abs().sum()
    safe_avg_magnitude = torch.where(avg_magnitude > 0, avg_magnitude, one)
    magnitude_ratio = torch.where(
        avg_magnitude > 0,
        sum_magnitude / safe_avg_magnitude,
        zero,
    )

    return {
        "sequence_summed": sequence_summed,
        "token_averaged": token_averaged,
        "magnitude_ratio": magnitude_ratio,
    }