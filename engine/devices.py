"""Selection of supported PyTorch training devices."""

import torch


def resolve_device(requested: str) -> str:
    """Prefer the strongest visible CUDA capability, then the largest memory capacity."""
    if requested == "auto":
        if not torch.cuda.is_available():
            return "cpu"
        indices = range(torch.cuda.device_count())
        properties = {index: torch.cuda.get_device_properties(index) for index in indices}
        if not properties:
            return "cpu"
        best = max(
            properties,
            key=lambda index: (
                properties[index].major,
                properties[index].minor,
                properties[index].total_memory,
                -index,
            ),
        )
        return f"cuda:{best}"

    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError) as error:
        raise ValueError(
            f"Invalid device {requested!r}. Use auto, cpu, cuda, or cuda:N."
        ) from error
    if device.type == "cpu" and device.index is None:
        return "cpu"
    if device.type != "cuda":
        raise ValueError(f"Unsupported device {requested!r}. Use auto, cpu, cuda, or cuda:N.")
    if not torch.cuda.is_available():
        raise ValueError(f"Device {requested!r} was requested, but PyTorch CUDA is unavailable.")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"Device cuda:{index} is outside the visible CUDA device range.")
    return f"cuda:{index}"
