def moving_median(values: list, window_size: int) -> list:
    """
    Returns the median of every complete sliding window.
    """
    medians = []
    mid = window_size // 2
    is_odd = window_size % 2 == 1

    for i in range(len(values) - window_size + 1):
        window = sorted(values[i : i + window_size])
        if is_odd:
            medians.append(float(window[mid]))
        else:
            medians.append((window[mid - 1] + window[mid]) / 2.0)

    return medians