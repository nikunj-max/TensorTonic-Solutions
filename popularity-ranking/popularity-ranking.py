def popularity_ranking(items: list, min_votes: int, global_mean: float) -> list:
    """
    Returns the weighted rating for every item.
    """
    m = min_votes
    c = global_mean
    m_c = m * c
    
    return [(v * r + m_c) / (v + m) for r, v in items]