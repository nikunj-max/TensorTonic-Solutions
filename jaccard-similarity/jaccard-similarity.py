def jaccard_similarity(set_a: list, set_b: list) -> float:
    """
    Returns the Jaccard similarity of the two item collections.
    """
    if not set_a and not set_b:
        return 0.0

    a = set(set_a)
    b = set(set_b)

    intersection_size = len(a & b)
    union_size = len(a) + len(b) - intersection_size

    return intersection_size / union_size