import torch
import triton
import triton.language as tl


@triton.jit
def rope_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    N, D,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    half_d = D // 2

    # Pair indices j in [0, BLOCK_SIZE) and validity mask
    pair_offsets = tl.arange(0, BLOCK_SIZE)
    mask = pair_offsets < half_d

    # Row base pointers: x/out have width D, cos/sin have width D // 2
    x_row_ptr = x_ptr + row_idx * D
    out_row_ptr = out_ptr + row_idx * D
    cos_row_ptr = cos_ptr + row_idx * half_d
    sin_row_ptr = sin_ptr + row_idx * half_d

    # Adjacent channel offsets (2j, 2j + 1)
    even_offsets = 2 * pair_offsets
    odd_offsets = even_offsets + 1

    # Load input pairs and trig table entries
    a = tl.load(x_row_ptr + even_offsets, mask=mask, other=0.0)
    b = tl.load(x_row_ptr + odd_offsets, mask=mask, other=0.0)
    c = tl.load(cos_row_ptr + pair_offsets, mask=mask, other=0.0)
    s = tl.load(sin_row_ptr + pair_offsets, mask=mask, other=0.0)

    # Apply 2D rotation to each pair
    out_even = a * c - b * s
    out_odd = a * s + b * c

    # Write rotated pairs to output
    tl.store(out_row_ptr + even_offsets, out_even, mask=mask)
    tl.store(out_row_ptr + odd_offsets, out_odd, mask=mask)


def solve(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch the RoPE kernel: rotate pairs of channels with per-row (cos, sin) tables.
    """
    N, D = x.shape
    BLOCK_SIZE = 1
    while BLOCK_SIZE < D // 2:
        BLOCK_SIZE *= 2
    if BLOCK_SIZE < 1:
        BLOCK_SIZE = 1
    grid = (N,)
    rope_kernel[grid](x, cos, sin, out, N, D, BLOCK_SIZE=BLOCK_SIZE)