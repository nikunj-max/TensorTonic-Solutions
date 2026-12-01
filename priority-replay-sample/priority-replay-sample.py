def priority_replay_sample(priorities: list, alpha: float, beta: float) -> list:
    """
    Returns sampling probabilities and normalized importance weights.
    """
    n = len(priorities)
    
    # 1. Compute powered priorities
    powered = [p ** alpha for p in priorities]
    total_priority = sum(powered)
    
    # 2. Compute sampling probabilities
    probabilities = [p / total_priority for p in powered]
    
    # 3. Compute raw importance sampling weights
    raw_weights = [(n * prob) ** (-beta) for prob in probabilities]
    
    # 4. Normalize weights by the maximum weight
    max_weight = max(raw_weights)
    normalized_weights = [w / max_weight for w in raw_weights]
    
    return [probabilities, normalized_weights]