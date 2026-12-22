def cache_aware_prefill_routing(
    request_token_counts,
    cached_prefix_lengths,
    worker_ids,
    worker_capacities,
):
    """
    Returns: dictionary containing assignments and worker loads
    """
    num_workers = len(worker_ids)
    assigned_tokens = [0] * num_workers
    uncached_loads = [0] * num_workers
    assignments = []

    for req_tokens, cache_row in zip(request_token_counts, cached_prefix_lengths):
        best_worker = None
        best_key = None

        for w in range(num_workers):
            projected_assigned = assigned_tokens[w] + req_tokens
            if projected_assigned > worker_capacities[w]:
                continue

            cached = cache_row[w]
            projected_uncached = uncached_loads[w] + (req_tokens - cached)
            remaining_capacity = worker_capacities[w] - projected_assigned

            key = (
                -cached,              # 1. Longest cached prefix
                projected_uncached,   # 2. Lowest projected uncached load
                -remaining_capacity,  # 3. Greatest remaining capacity after assignment
                worker_ids[w],        # 4. Lowest worker ID
            )

            if best_key is None or key < best_key:
                best_key = key
                best_worker = w

        if best_worker is None:
            assignments.append(-1)
        else:
            assignments.append(worker_ids[best_worker])
            assigned_tokens[best_worker] += req_tokens
            uncached_loads[best_worker] += req_tokens - cache_row[best_worker]

    return {
        "assignments": assignments,
        "worker_uncached_loads": uncached_loads,
    }