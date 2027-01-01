import math


def memory_accountant(
    param_shapes: list[list[int]],
    param_bytes_per_element: int,
    grad_bytes_per_element: int,
    activation_shapes: list[list[int]],
    activation_bytes_per_element: int,
    optimizer: str,
    optimizer_bytes_per_element: int,
) -> dict:
    """
    Returns integer byte counts for parameters, gradients, activations, optimizer_state, and total.
    """
    optimizer_state_copies = {
        "sgd": 0,
        "adagrad": 1,
        "adam": 2,
    }
    if optimizer not in optimizer_state_copies:
        raise ValueError(f"Unsupported optimizer: {optimizer!r}")

    param_elements = sum(math.prod(shape) for shape in param_shapes)
    activation_elements = sum(math.prod(shape) for shape in activation_shapes)

    parameters = param_elements * param_bytes_per_element
    gradients = param_elements * grad_bytes_per_element
    activations = activation_elements * activation_bytes_per_element
    optimizer_state = (
        param_elements
        * optimizer_state_copies[optimizer]
        * optimizer_bytes_per_element
    )
    total = parameters + gradients + activations + optimizer_state

    return {
        "parameters": parameters,
        "gradients": gradients,
        "activations": activations,
        "optimizer_state": optimizer_state,
        "total": total,
    }
