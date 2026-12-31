import numpy as np


def mean_average_precision(
    y_true_list: list, y_score_list: list, k: int | None = None
) -> dict:
    """
    Returns a dictionary with map_value and ap_per_query.
    """
    ap_per_query = []

    for y_true, y_score in zip(y_true_list, y_score_list):
        y_true_arr = np.asarray(y_true, dtype=int)
        y_score_arr = np.asarray(y_score, dtype=float)

        # Keep R as the full count of relevant items before any cutoff at k
        total_relevant = int(np.sum(y_true_arr))
        if total_relevant == 0 or (k is not None and k <= 0):
            ap_per_query.append(0.0)
            continue

        order = np.argsort(-y_score_arr, kind="stable")
        ranked_true = y_true_arr[order]

        if k is not None:
            ranked_true = ranked_true[:k]

        cumulative_relevant = np.cumsum(ranked_true)
        ranks = np.arange(1, ranked_true.size + 1)
        precisions = cumulative_relevant / ranks

        ap = float(np.sum(precisions * ranked_true) / total_relevant)
        ap_per_query.append(ap)

    map_value = float(np.mean(ap_per_query)) if ap_per_query else 0.0

    return {
        "map_value": map_value,
        "ap_per_query": ap_per_query,
    }