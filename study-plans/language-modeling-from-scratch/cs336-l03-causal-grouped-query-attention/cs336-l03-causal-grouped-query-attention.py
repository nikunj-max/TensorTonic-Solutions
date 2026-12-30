import math
import torch


def causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Returns the attention tensor with the same shape and dtype as q.
    """
    batch_size, num_q_heads, seq_len, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads

    # Compute in float32 without modifying inputs or duplicating K/V heads.
    q_f = q.to(torch.float32).reshape(
        batch_size, num_kv_heads, group_size, seq_len, head_dim
    )
    k_f = k.to(torch.float32).unsqueeze(2)  # (B, H_kv, 1, S, D)
    v_f = v.to(torch.float32).unsqueeze(2)  # (B, H_kv, 1, S, D)

    # matmul broadcasts the singleton group axis of K^T across group_size.
    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) / math.sqrt(head_dim)

    # Mask future key positions (strictly above the main diagonal) with -inf.
    future_mask = torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device),
        diagonal=1,
    )
    scores = scores.masked_fill(future_mask, float("-inf"))

    attn_weights = torch.softmax(scores, dim=-1)
    # matmul broadcasts the singleton group axis of V across group_size.
    out = torch.matmul(attn_weights, v_f)

    return out.reshape(batch_size, num_q_heads, seq_len, head_dim).to(q.dtype)