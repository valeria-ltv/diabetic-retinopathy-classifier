import pytest
import torch
from torch import nn

from src.models.train import train


class _SimpleTrainNet(nn.Module):
    """Small linear model for testing classification and regression outputs."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(
            x.view(x.size(0), -1)
        )  # Flatten input to (batch_size, in_features)


def test_train_weighted_loss():
    """Verify that the training function computes a weighted loss correctly."""
    model = _SimpleTrainNet(in_features=1, out_features=1)

    with torch.no_grad():
        # Set weights and bias to produce a linear function: output = input + 2
        model.fc.weight.copy_(torch.tensor([[1.0]]))
        model.fc.bias.copy_(torch.tensor([2.0]))

    batches = [
        {
            "image": torch.tensor([[-2.0], [0.0], [1.0]]),
            # Expected outputs for inputs -2.0, 0.0, and 1.0 are 0.0, 2.0, and 3.0, respectively.
            "label": torch.tensor([0, 2, 3], dtype=torch.int64),
        },
        {
            "image": torch.tensor([[2.0]]),
            # Expected output for input 2.0 is 4.0, but label is set to 5
            # to test that loss is computed correctly (as weighted average).
            "label": torch.tensor([5], dtype=torch.int64),
        },
    ]

    # Set learning rate to 0.0 to prevent weight updates
    # during the test to result in a predictable loss value.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    loss_fn = nn.MSELoss()

    avg_loss = train(
        model=model,
        train_loader=batches,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device="cpu",
        prepare_targets=lambda t: t.float(),
        prepare_outputs=lambda o: o.squeeze(-1),
    )

    assert isinstance(avg_loss, float)
    # Expected loss is computed as follows:
    # For the first batch: (0-0)^2 + (2-2)^2 + (3-3)^2 = 0
    # For the second batch: (4-5)^2 = 1
    # Total loss = (0 * 3 + 1 * 1) / (3 + 1) = 1 / 4 = 0.25
    assert avg_loss == pytest.approx(1.0 / 4.0)


def test_train_sets_model_to_training_mode():
    """Verify that train() sets the model to training mode and keeps it there."""
    model = _SimpleTrainNet(in_features=1, out_features=1)
    model.eval()

    batches = [
        {
            "image": torch.tensor([[1.0], [2.0]]),
            "label": torch.tensor([1, 2], dtype=torch.int64),
        }
    ]

    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    loss_fn = nn.MSELoss()

    train(
        model=model,
        train_loader=batches,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device="cpu",
        prepare_targets=lambda t: t.float(),
        prepare_outputs=lambda o: o.squeeze(-1),
    )

    assert model.training is True


def test_train_weights_changed_with_nonzero_lr():
    """Verify that train() updates model weights when learning rate is non-zero."""
    model = _SimpleTrainNet(in_features=1, out_features=1)

    with torch.no_grad():
        # Set weights and bias to produce a linear function: output = input + 2
        model.fc.weight.copy_(torch.tensor([[1.0]]))
        model.fc.bias.copy_(torch.tensor([2.0]))

    batches = [
        {
            "image": torch.tensor([[1.0]]),
            # Expected output for input 1.0 is 3.0, but label is
            # set to 5 to ensure a non-zero loss and weight update.
            "label": torch.tensor([5], dtype=torch.int64),
        }
    ]

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()

    # Capture initial weights and bias
    initial_weight = model.fc.weight.detach().clone()
    initial_bias = model.fc.bias.detach().clone()

    train(
        model=model,
        train_loader=batches,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device="cpu",
        prepare_targets=lambda t: t.float(),
        prepare_outputs=lambda o: o.squeeze(-1),
    )

    # Check that weights and bias have changed after training
    assert not torch.equal(model.fc.weight, initial_weight)
    assert not torch.equal(model.fc.bias, initial_bias)
