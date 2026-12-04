import numpy as np


def _get_group_and_liberties(
    board: np.ndarray, start_row: int, start_col: int
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Return the connected stone group and its empty adjacent liberties."""
    n = board.shape[0]
    color = board[start_row, start_col]
    group = {(start_row, start_col)}
    liberties: set[tuple[int, int]] = set()
    stack = [(start_row, start_col)]

    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                cell = board[nr, nc]
                if cell == 0:
                    liberties.add((nr, nc))
                elif cell == color and (nr, nc) not in group:
                    group.add((nr, nc))
                    stack.append((nr, nc))

    return group, liberties


def legal_go_action_mask(
    board: list,
    player: int,
    seen_positions: list,
    consecutive_passes: int,
    move_count: int,
) -> np.ndarray:
    """
    Returns: a Boolean NumPy array of legality flags, with pass last.
    """
    board_arr = np.array(board, dtype=np.int8)
    n = board_arr.shape[0]
    area = n * n
    mask = np.zeros(area + 1, dtype=bool)

    # Terminal state: all actions (including pass) are illegal.
    if consecutive_passes >= 2 or move_count >= 2 * area:
        return mask

    # Pass is always legal in nonterminal states.
    mask[area] = True

    # Precompute byte hashes of all seen positions for O(1) superko checks.
    seen_hashes = {np.array(pos, dtype=np.int8).tobytes() for pos in seen_positions}
    opponent = -player

    for action in range(area):
        r, c = divmod(action, n)
        if board_arr[r, c] != 0:
            continue

        candidate = board_arr.copy()
        candidate[r, c] = player

        # 1. Resolve captures of adjacent opponent groups first.
        checked_opponent: set[tuple[int, int]] = set()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < n
                and 0 <= nc < n
                and candidate[nr, nc] == opponent
                and (nr, nc) not in checked_opponent
            ):
                opp_group, opp_liberties = _get_group_and_liberties(candidate, nr, nc)
                checked_opponent.update(opp_group)
                if not opp_liberties:
                    for gr, gc in opp_group:
                        candidate[gr, gc] = 0

        # 2. Reject suicide (played stone's group has no liberties after captures).
        _, own_liberties = _get_group_and_liberties(candidate, r, c)
        if not own_liberties:
            continue

        # 3. Reject positional-superko violations.
        if candidate.tobytes() in seen_hashes:
            continue

        mask[action] = True

    return mask