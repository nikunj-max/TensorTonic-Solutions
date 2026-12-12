import torch
import torch.nn.functional as F


def symmetric_clip_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    temperature: int | float,
) -> dict:
    """
    Returns a dict: loss and two directional accuracies (scalars), similarities (tensor).
    """
    dtype = image_embeddings.dtype
    device = image_embeddings.device

    # L2-normalize each row with denominator clamped to at least 1e-12.
    # For float16, 1e-12 underflows to 0.0, so normalize in float32 to keep zero rows finite.
    if dtype == torch.float16:
        image_norm = F.normalize(image_embeddings.float(), p=2.0, dim=-1, eps=1e-12).to(dtype)
        text_norm = F.normalize(text_embeddings.float(), p=2.0, dim=-1, eps=1e-12).to(dtype)
    else:
        image_norm = F.normalize(image_embeddings, p=2.0, dim=-1, eps=1e-12)
        text_norm = F.normalize(text_embeddings, p=2.0, dim=-1, eps=1e-12)

    similarities = (image_norm @ text_norm.T) / temperature

    batch_size = image_embeddings.shape[0]
    targets = torch.arange(batch_size, device=device)

    loss_i2t = F.cross_entropy(similarities, targets)
    loss_t2i = F.cross_entropy(similarities.T, targets)
    loss = 0.5 * (loss_i2t + loss_t2i)

    image_to_text_accuracy = (similarities.argmax(dim=1) == targets).to(dtype).mean()
    text_to_image_accuracy = (similarities.argmax(dim=0) == targets).to(dtype).mean()

    return {
        "loss": loss,
        "similarities": similarities,
        "image_to_text_accuracy": image_to_text_accuracy,
        "text_to_image_accuracy": text_to_image_accuracy,
    }
