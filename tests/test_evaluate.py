import numpy as np
import pytest
import torch
from torch import nn

from src.models.evaluate import evaluate, predict_raw


class _SimpleEvalNet(nn.Module):
    """Small linear model for testing classification and regression outputs."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(
            x.view(x.size(0), -1)
        )  # Flatten input to (batch_size, in_features)


def test_evaluate_classification_varied_batches() -> None:
    """Verify classification output shapes and handling of a single-sample last batch."""
    torch.manual_seed(0)

    model = _SimpleEvalNet(in_features=32 * 32, out_features=5)
    model.eval()

    batches = [
        {
            "image": torch.randn(8, 32, 32),
            "label": torch.tensor([0, 1, 0, 3, 2, 4, 1, 0], dtype=torch.int64),
        },
        {
            "image": torch.randn(1, 32, 32),
            "label": torch.tensor([1], dtype=torch.int64),
        },
    ]

    loss, targets, outputs = evaluate(
        model=model,
        data_loader=batches,
        loss_fn=nn.CrossEntropyLoss(),
        device="cpu",
        prepare_targets=lambda t: t,
        prepare_outputs=lambda o: o,
    )

    assert isinstance(loss, float) and np.isfinite(loss)
    assert targets.dtype == np.int64
    assert targets.shape == (9,)
    assert outputs.shape == (9, 5)


def test_evaluate_regression_transforms_and_weighted_loss() -> None:
    """Verify output squeezing, target preservation, expected output values, and weighted loss."""
    model = _SimpleEvalNet(in_features=1, out_features=1)

    with torch.no_grad():
        # Set weights and bias to produce a linear function: output = input + 2
        model.fc.weight.copy_(torch.tensor([[1.0]]))
        model.fc.bias.copy_(torch.tensor([2.0]))
    model.eval()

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

    loss, targets, outputs = evaluate(
        model=model,
        data_loader=batches,
        loss_fn=nn.MSELoss(),
        device="cpu",
        prepare_targets=lambda t: t.float(),
        prepare_outputs=lambda o: o.squeeze(-1),
    )

    assert isinstance(loss, float)
    # Expected loss is computed as follows:
    # For the first batch: (0-0)^2 + (2-2)^2 + (3-3)^2 = 0
    # For the second batch: (4-5)^2 = 1
    # Total loss = (0 * 3 + 1 * 1) / (3 + 1) = 1 / 4 = 0.25
    assert loss == pytest.approx(1.0 / 4.0)
    assert targets.dtype == np.int64
    assert np.array_equal(targets, np.array([0, 2, 3, 5], dtype=np.int64))
    assert outputs.shape == (4,)
    assert np.allclose(outputs, np.array([0.0, 2.0, 3.0, 4.0], dtype=np.float32))


def test_evaluate_sets_model_to_evaluation_mode():
    """Verify that evaluate() sets the model to evaluation mode and keeps it there."""
    model = _SimpleEvalNet(in_features=1, out_features=1)
    model.train()

    batches = [
        {
            "image": torch.tensor([[1.0], [2.0]]),
            "label": torch.tensor([1, 2], dtype=torch.int64),
        }
    ]

    evaluate(
        model=model,
        data_loader=batches,
        loss_fn=nn.MSELoss(),
        device="cpu",
        prepare_targets=lambda t: t.float(),
        prepare_outputs=lambda o: o.squeeze(-1),
    )

    assert model.training is False


def test_predict_raw_shapes_and_eval_mode() -> None:
    """Verify output shapes for non-divisible batches and eval mode."""
    torch.manual_seed(0)
    model = _SimpleEvalNet(in_features=2, out_features=3)
    model.train()

    batches = [
        {
            "image": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            "label": torch.tensor([0, 1, 2], dtype=torch.int64),
        },
        {
            "image": torch.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]),
            "label": torch.tensor([1, 0, 2], dtype=torch.int64),
        },
        {
            "image": torch.tensor([[13.0, 14.0]]),
            "label": torch.tensor([1], dtype=torch.int64),
        },
    ]

    targets, outputs = predict_raw(model=model, data_loader=batches, device="cpu")

    assert targets.shape == (7,)
    assert outputs.shape == (7, 3)
    assert np.array_equal(targets, np.array([0, 1, 2, 1, 0, 2, 1], dtype=np.int64))
    assert model.training is False