from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def evaluate(model: nn.Module, 
             data_loader: DataLoader, 
             loss_fn: nn.Module, 
             device: str, 
             prepare_targets: Callable[[torch.Tensor], torch.Tensor],
             prepare_outputs: Callable[[torch.Tensor], torch.Tensor]) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate the model on the given dataset.
    Sets the model to evaluation mode and leaves it in that state.
    
    Args:
        model (nn.Module): The PyTorch model to evaluate.
        data_loader (DataLoader): DataLoader for the dataset.
        loss_fn (nn.Module): Loss function used for evaluation.
        device (str): Device to run the evaluation on (e.g., 'cpu' or 'cuda')
        prepare_targets (Callable[[torch.Tensor], torch.Tensor]): Function to prepare target values. 
            Takes labels `torch.Tensor` (batch_size,) and returns prepared `torch.Tensor`
            (batch_size,) with dtype needed by `loss_fn` (float32 or int64). 
            Must match the preparation used in `train`. 
        prepare_outputs (Callable[[torch.Tensor], torch.Tensor]): Function to prepare model outputs. 
            Takes raw model output `torch.Tensor` (batch_size, ...) and returns prepared
            `torch.Tensor` ((batch_size,) or (batch_size, num_classes)) for `loss_fn`. 
            Must match the preparation used in `train`. 
    
    Returns:
        tuple[float, np.ndarray, np.ndarray]: A tuple containing:
            - Average loss over the dataset.
            - Array of original dataset labels.
            - Array of prepared model predictions after `prepare_outputs`.
    """
    model.eval()
    val_loss = 0.0
    total_samples = 0
    outputs = []
    targets = []

    with torch.no_grad():
        for batch in data_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            out = model(images)
            out = prepare_outputs(out)

            loss = loss_fn(out, prepare_targets(labels))
            current_batch_size = images.shape[0]
            total_samples += current_batch_size
            val_loss += loss.item() * current_batch_size

            outputs.append(out.cpu().numpy())
            targets.append(labels.cpu().numpy())

    avg_val_loss = val_loss / total_samples
    targets = np.concatenate(targets, axis=0)
    outputs = np.concatenate(outputs, axis=0)
    return avg_val_loss, targets, outputs