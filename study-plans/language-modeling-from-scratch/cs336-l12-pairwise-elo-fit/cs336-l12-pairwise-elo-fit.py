import math
from collections import deque
import torch


def pairwise_elo_fit(
    num_models: int,
    model_a: torch.Tensor,
    model_b: torch.Tensor,
    outcomes: torch.Tensor,
    steps: int,
    learning_rate: int | float,
) -> dict:
    """
    Returns a dict: ratings, rankings, fitted_probabilities, component_ids (tensors), connected (bool).
    """
    device = outcomes.device
    num_comparisons = outcomes.numel()
    scale = math.log(10.0) / 400.0

    ratings = torch.zeros(num_models, dtype=torch.float64, device=device)

    if num_comparisons > 0:
        step_scale = float(learning_rate) * scale / num_comparisons
        for _ in range(steps):
            probs = torch.sigmoid(scale * (ratings[model_a] - ratings[model_b]))
            residuals = outcomes - probs

            grad = torch.zeros(num_models, dtype=torch.float64, device=device)
            grad.index_add_(0, model_a, residuals)
            grad.index_add_(0, model_b, -residuals)

            ratings = ratings + step_scale * grad
            ratings = ratings - ratings.mean()

        fitted_probabilities = torch.sigmoid(
            scale * (ratings[model_a] - ratings[model_b])
        )
    else:
        fitted_probabilities = torch.empty(0, dtype=torch.float64, device=device)

    # Rank by descending final rating, breaking exact ties by lower model index
    ratings_list = ratings.tolist()
    rankings_list = sorted(range(num_models), key=lambda i: (-ratings_list[i], i))
    rankings = torch.tensor(rankings_list, dtype=torch.int64, device=device)

    # Find undirected connected components, numbered by smallest model index
    adj: list[list[int]] = [[] for _ in range(num_models)]
    for a, b in zip(model_a.tolist(), model_b.tolist()):
        adj[a].append(b)
        adj[b].append(a)

    comp_ids = [-1] * num_models
    num_components = 0
    for start in range(num_models):
        if comp_ids[start] != -1:
            continue
        queue = deque([start])
        comp_ids[start] = num_components
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if comp_ids[v] == -1:
                    comp_ids[v] = num_components
                    queue.append(v)
        num_components += 1

    component_ids = torch.tensor(comp_ids, dtype=torch.int64, device=device)
    connected = num_components == 1

    return {
        "ratings": ratings,
        "rankings": rankings,
        "fitted_probabilities": fitted_probabilities,
        "component_ids": component_ids,
        "connected": connected,
    }