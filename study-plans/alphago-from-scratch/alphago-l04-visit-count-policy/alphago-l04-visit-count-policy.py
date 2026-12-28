import numpy as np


def visit_count_policy(
    visits: np.ndarray,
    legal_mask: np.ndarray,
    temperature: float,
    uniform_draw: float | None,
) -> tuple[np.ndarray, int]:
    """
    Returns the float64 policy array and selected action index.
    """
    visits = np.asarray(visits)
    legal_mask = np.asarray(legal_mask, dtype=bool)

    policy = np.zeros(visits.shape, dtype=np.float64)
    legal_indices = np.flatnonzero(legal_mask)
    legal_visits = visits[legal_indices]

    if temperature == 0.0:
        best_pos = int(np.argmax(legal_visits))
        action = int(legal_indices[best_pos])
        policy[action] = 1.0
        return policy, action

    max_visit = int(legal_visits.max())
    if max_visit == 0:
        policy[legal_indices] = 1.0 / len(legal_indices)
    else:
        weights = np.zeros(legal_visits.shape, dtype=np.float64)
        pos = legal_visits > 0
        ratio = legal_visits[pos].astype(np.float64) / float(max_visit)
        weights[pos] = np.exp(np.log(ratio) / temperature)
        policy[legal_indices] = weights / weights.sum()

    support_indices = np.flatnonzero(policy > 0.0)
    cdf = np.cumsum(policy[support_indices], dtype=np.float64)
    if cdf[-1] < 1.0:
        cdf[-1] = 1.0

    draw_pos = int(np.searchsorted(cdf, uniform_draw, side="right"))
    action = int(support_indices[draw_pos])
    return policy, action