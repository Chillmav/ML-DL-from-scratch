"""Delayed-recall data checks and numerical comparisons against PyTorch.

Run explicitly with: python -m pytest DL/tests/test_rnn_advanced.py -q
"""

import numpy as np
import pytest

from DL.experiments.rnn_advanced import load_data
from DL.optim.adam import Adam
from DL.structures.layers.layers import RNN, RNNCell
from DL.structures.layers.loss import mse
from DL.structures.layers.nn import Sequential
from DL.structures.tensor import Tensor
from DL.utils.grad_clip import clip_gradients


@pytest.fixture
def data():
    return load_data()


@pytest.fixture
def matching_models():
    """Use identical weights, float64, and only one trainable bias in both models."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(42)
    cell = RNNCell(2, 3, non_linearity="tanh")
    cell.W_xh.data[:] = rng.normal(0.0, 0.2, size=(2, 3))
    orthogonal, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    cell.W_hh.data[:] = 0.9 * orthogonal
    cell.b_h.data[:] = rng.normal(0.0, 0.05, size=(1, 3))
    model = Sequential(RNN(cell))

    reference = torch.nn.RNN(
        input_size=2, hidden_size=3, nonlinearity="tanh", batch_first=True
    ).double()
    with torch.no_grad():
        reference.weight_ih_l0.copy_(torch.from_numpy(cell.W_xh.data.T))
        reference.weight_hh_l0.copy_(torch.from_numpy(cell.W_hh.data.T))
        reference.bias_ih_l0.copy_(torch.from_numpy(cell.b_h.data[0]))
        reference.bias_hh_l0.zero_()
    reference.bias_hh_l0.requires_grad_(False)
    return torch, model, cell, reference


@pytest.mark.parametrize("split,count", [("train", 24), ("test", 8)])
def test_dataset_shapes_targets_and_memory_pairs(data, split, count):
    X_train, y_train, X_test, y_test = data
    X, y = (X_train, y_train) if split == "train" else (X_test, y_test)
    assert X.shape == (count, 16, 2)
    assert y.shape == (count, 3)
    assert X.dtype == y.dtype == np.dtype(np.float64)
    assert np.isfinite(X).all() and np.isfinite(y).all()

    expected = np.column_stack((X[:, 0, 0], X[:, 0, 1], X[:, 1, 0]))
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(X[::2, 2:, :], X[1::2, 2:, :])
    assert np.all(np.any(y[::2] != y[1::2], axis=1))


@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("loss_source", ["final_state", "all_timesteps"])
def test_rnn_outputs_loss_and_gradients_match_torch(data, matching_models, split, loss_source):
    torch, model, cell, reference = matching_models
    X_train, y_train, X_test, y_test = data
    X, y = (X_train, y_train) if split == "train" else (X_test, y_test)
    inputs = Tensor(X.copy())
    torch_inputs = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    torch_targets = torch.tensor(y, dtype=torch.float64)

    outputs, state = model(inputs)
    torch_outputs, torch_state = reference(torch_inputs)
    assert len(outputs) == X.shape[1]
    assert state is outputs[-1]
    assert state.data.shape == y.shape
    np.testing.assert_allclose(
        np.stack([out.data for out in outputs], axis=1),
        torch_outputs.detach().numpy(), rtol=1e-9, atol=1e-11,
    )
    np.testing.assert_allclose(
        state.data, torch_state[0].detach().numpy(), rtol=1e-9, atol=1e-11
    )

    if loss_source == "final_state":
        loss = mse(state, y)
        torch_loss = torch.nn.functional.mse_loss(torch_state[0], torch_targets)
    else:
        # Reusing y at every position is a gradient stress test, not the recall task.
        loss = sum(mse(out, y) for out in outputs) / len(outputs)
        expanded_targets = torch_targets[:, None, :].expand_as(torch_outputs)
        torch_loss = torch.nn.functional.mse_loss(torch_outputs, expanded_targets)

    np.testing.assert_allclose(loss.item(), torch_loss.item(), rtol=1e-9, atol=1e-11)
    loss.backward()
    torch_loss.backward()
    np.testing.assert_allclose(inputs.grad, torch_inputs.grad.numpy(), rtol=1e-8, atol=1e-10)
    for actual, expected in (
        (cell.W_xh.grad, reference.weight_ih_l0.grad.numpy().T),
        (cell.W_hh.grad, reference.weight_hh_l0.grad.numpy().T),
        (cell.b_h.grad, reference.bias_ih_l0.grad.numpy()[None, :]),
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_clipped_adam_updates_match_torch_across_fresh_graphs(data, matching_models):
    torch, model, cell, reference = matching_models
    X_train, y_train, _, _ = data
    parameters = model.parameters()
    reference_parameters = [p for p in reference.parameters() if p.requires_grad]
    optimizer = Adam(parameters, lr=0.001)
    reference_optimizer = torch.optim.Adam(reference_parameters, lr=0.001)
    torch_inputs = torch.tensor(X_train, dtype=torch.float64)
    torch_targets = torch.tensor(y_train, dtype=torch.float64)

    for _ in range(3):
        parameter_values = [p.data.copy() for p in parameters]
        model.zero_grad()
        reference_optimizer.zero_grad()
        for parameter, saved in zip(parameters, parameter_values):
            assert parameter.grad.shape == parameter.data.shape
            np.testing.assert_array_equal(parameter.grad, np.zeros_like(parameter.data))
            np.testing.assert_array_equal(parameter.data, saved)

        _, state = model(X_train)
        _, torch_state = reference(torch_inputs)
        loss = mse(state, y_train)
        torch_loss = torch.nn.functional.mse_loss(torch_state[0], torch_targets)
        np.testing.assert_allclose(loss.item(), torch_loss.item(), rtol=1e-8, atol=1e-10)
        loss.backward()
        torch_loss.backward()

        # Guarantee that clipping is exercised, independently of gradient magnitude.
        norm = np.sqrt(sum(np.sum(p.grad ** 2) for p in parameters))
        assert np.isfinite(norm) and norm > 0
        threshold = norm / 2
        before_clipping = [p.grad.copy() for p in parameters]
        clip_gradients(model, gradient_clip_val=threshold)
        for parameter, previous in zip(parameters, before_clipping):
            np.testing.assert_allclose(parameter.grad, previous / 2, rtol=1e-9, atol=1e-11)

        # Use the same exact clipping rule; torch's helper adds an epsilon.
        reference_norm = torch.sqrt(sum((p.grad ** 2).sum() for p in reference_parameters))
        reference_scale = min(1.0, threshold / reference_norm.item())
        for parameter in reference_parameters:
            parameter.grad.mul_(reference_scale)

        optimizer.step()
        reference_optimizer.step()
        for actual, expected in (
            (cell.W_xh.data, reference.weight_ih_l0.detach().numpy().T),
            (cell.W_hh.data, reference.weight_hh_l0.detach().numpy().T),
            (cell.b_h.data, reference.bias_ih_l0.detach().numpy()[None, :]),
        ):
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_long_sequence_backward_matches_torch(data, matching_models):
    torch, model, cell, reference = matching_models
    X_train, y_train, _, _ = data
    # 512 timesteps create a graph deep enough to expose recursive traversal limits.
    X = np.tile(X_train[:1], (1, 32, 1))
    inputs = Tensor(X.copy())
    torch_inputs = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    _, state = model(inputs)
    _, torch_state = reference(torch_inputs)
    loss = mse(state, y_train[:1])
    torch_loss = torch.nn.functional.mse_loss(
        torch_state[0], torch.tensor(y_train[:1], dtype=torch.float64)
    )
    loss.backward()
    torch_loss.backward()
    np.testing.assert_allclose(state.data, torch_state[0].detach().numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(inputs.grad, torch_inputs.grad.numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(
        cell.W_hh.grad, reference.weight_hh_l0.grad.numpy().T, rtol=1e-8, atol=1e-10
    )
