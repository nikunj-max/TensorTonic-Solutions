import math
import torch
import torch.nn.functional as F


def parameter_matched_swiglu(
    x: torch.Tensor,
    w_g: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    base_params: int,
) -> dict:
    """
    Returns output, hidden_width, and parameter_count in a dictionary.
    """
    d = x.shape[-1]
    max_h = w_g.shape[1]

    # Half-up rounding via integer arithmetic (equivalent to math.floor(P / (3d) + 0.5))
    target_h = (2 * base_params + 3 * d) // (6 * d)
    h = int(min(max_h, max(1, target_h)))

    # Slice the active pool and cast inputs to float32 without modifying originals
    x_f32 = x.to(torch.float32)
    wg_f32 = w_g[:, :h].to(torch.float32)
    wv_f32 = w_v[:, :h].to(torch.float32)
    wo_f32 = w_o[:h, :].to(torch.float32)

    gate = F.silu(x_f32 @ wg_f32)
    value = x_f32 @ wv_f32
    y = (gate * value) @ wo_f32

    return {
        "output": y.to(dtype=x.dtype),
        "hidden_width": h,
        "parameter_count": int(3 * d * h),
    }