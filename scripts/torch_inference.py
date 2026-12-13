"""Device placement for the course's frozen model evaluations."""

import torch


def prepare_for_inference(model: torch.nn.Module, device: torch.device) -> None:
    """Disable training layers and move the model to the input device in place."""
    model.eval()
    model.to(device=device)
