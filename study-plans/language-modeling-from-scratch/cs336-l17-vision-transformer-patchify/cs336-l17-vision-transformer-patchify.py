import torch


def vision_transformer_patchify(
    images: torch.Tensor,
    patch_height: int,
    patch_width: int,
) -> dict:
    """
    Returns a dict: tokens (image dtype), coordinates (int64 tensor).
    """
    if images.ndim != 4:
        raise ValueError(
            f"Expected a 4D tensor (B, C, H, W), got shape {tuple(images.shape)}."
        )
    if patch_height <= 0 or patch_width <= 0:
        raise ValueError("patch_height and patch_width must be positive integers.")

    batch, channels, height, width = images.shape
    if height % patch_height != 0 or width % patch_width != 0:
        raise ValueError(
            f"Image size ({height}, {width}) must be divisible by "
            f"patch size ({patch_height}, {patch_width})."
        )

    grid_rows = height // patch_height
    grid_cols = width // patch_width
    patch_count = grid_rows * grid_cols

    # (B, C, H, W) -> (B, C, G_h, P_h, G_w, P_w) -> (B, G_h, G_w, C, P_h, P_w) -> (B, N, C*P_h*P_w)
    tokens = (
        images.reshape(batch, channels, grid_rows, patch_height, grid_cols, patch_width)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(batch, patch_count, channels * patch_height * patch_width)
    )

    row_indices = torch.arange(grid_rows, dtype=torch.int64, device=images.device)
    col_indices = torch.arange(grid_cols, dtype=torch.int64, device=images.device)
    grid_row, grid_col = torch.meshgrid(row_indices, col_indices, indexing="ij")
    coordinates = torch.stack((grid_row, grid_col), dim=-1).reshape(patch_count, 2)

    return {
        "tokens": tokens,
        "coordinates": coordinates,
    }