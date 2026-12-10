def catalog_coverage(recommendations: list, n_items: int) -> float:
    """
    Returns the fraction of catalog items that were recommended.
    """
    if n_items == 0:
        return 0.0

    unique_items = set()
    for user_recs in recommendations:
        unique_items.update(user_recs)

    return len(unique_items) / n_items