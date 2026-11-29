import torch


def topk_moe_router(
    x: torch.Tensor,
    w_router: torch.Tensor,
    expert_outputs: torch.Tensor,
    shared_output: torch.Tensor,
    k: int,
) -> dict:
    """
    Returns tensors in a dict: output, selected_experts, selected_weights, token_fraction, probability_mass.
    """
    orig_dtype = x.dtype
    device = x.device
    num_tokens = x.shape[0]
    num_experts = w_router.shape[1]
    d_out = expert_outputs.shape[2]

    # 1. Compute router scores in float32: (T, E)
    scores = x.to(torch.float32) @ w_router.to(torch.float32)

    # 2. Stable descending sort preserves lower-index tie breaking: (T, E) -> (T, k)
    sorted_scores, sorted_indices = torch.sort(scores, dim=-1, descending=True, stable=True)
    top_scores = sorted_scores[:, :k]
    selected_experts = sorted_indices[:, :k].to(torch.int64)

    # 3. Softmax over selected scores: (T, k)
    selected_weights = torch.softmax(top_scores, dim=-1)

    # 4. Gather selected expert outputs and compute weighted sum + shared output: (T, Dout)
    gather_idx = selected_experts.unsqueeze(-1).expand(-1, -1, d_out)
    gathered_outputs = torch.gather(expert_outputs.to(torch.float32), dim=1, index=gather_idx)
    routed_output = (selected_weights.unsqueeze(-1) * gathered_outputs).sum(dim=1)
    output = shared_output.to(torch.float32) + routed_output

    # 5. Load statistics: (E,)
    selected_mask = torch.zeros((num_tokens, num_experts), dtype=torch.float32, device=device)
    selected_mask.scatter_(dim=1, index=selected_experts, value=1.0)
    token_fraction = selected_mask.mean(dim=0)

    all_probs = torch.softmax(scores, dim=-1)
    probability_mass = all_probs.mean(dim=0)

    return {
        "output": output.to(orig_dtype),
        "selected_experts": selected_experts,
        "selected_weights": selected_weights.to(orig_dtype),
        "token_fraction": token_fraction.to(orig_dtype),
        "probability_mass": probability_mass.to(orig_dtype),
    }