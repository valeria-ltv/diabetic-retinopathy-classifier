from collections.abc import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader


def train(model: nn.Module,
          train_loader: DataLoader, 
          loss_fn: nn.Module, 
          optimizer: torch.optim.Optimizer, 
          device: str,
          prepare_targets: Callable[[torch.Tensor], torch.Tensor],
          prepare_outputs: Callable[[torch.Tensor], torch.Tensor]) -> float:
    """
    Train the model for one epoch on the given dataset. Model 
    parameters are updated in-place using the provided optimizer. 
    Sets the model to training mode and leaves it in that state.

    Args:
        model (nn.Module): The PyTorch model to train.
        train_loader (DataLoader): DataLoader for the training dataset.
        loss_fn (nn.Module): Loss function used for training.
        optimizer (torch.optim.Optimizer): Optimizer for updating model parameters. 
        device (str): Device to run the training on (e.g., 'cpu' or 'cuda')
        prepare_targets (Callable[[torch.Tensor], torch.Tensor]): Function to prepare target values. 
            Takes labels `torch.Tensor` (batch_size,) and returns prepared `torch.Tensor`
            (batch_size,) with dtype needed by `loss_fn` (float32 or int64).
            Must match the preparation used in `evaluate`.
        prepare_outputs (Callable[[torch.Tensor], torch.Tensor]): Function to prepare model outputs. 
            Takes raw model output `torch.Tensor` (batch_size, ...) and returns prepared
            `torch.Tensor` ((batch_size,) or (batch_size, num_classes)) for `loss_fn`.
            Must match the preparation used in `evaluate`.

    Returns:
        float: Sample-weighted average loss across the epoch while weights were being updated.
    """
    model.train()
    train_loss = 0.0
    total_samples = 0

    for batch in train_loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        out = model(images)
        out = prepare_outputs(out)

        loss = loss_fn(out, prepare_targets(labels))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        current_batch_size = images.shape[0]
        total_samples += current_batch_size
        train_loss += loss.item() * current_batch_size

    avg_train_loss = train_loss / total_samples
    return avg_train_loss