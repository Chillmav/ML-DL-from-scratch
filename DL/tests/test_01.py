from DL.structures.tensor import Tensor
import torch
import numpy as np
from DL.structures.layers.layers import Linear, ReLU
import pytest
from DL.structures.layers.loss import mce

def test_gradient_accumulation():

    data = np.arange(1, 10, dtype=np.float32).reshape(1, -1)
    X = Tensor(data=data)

    X_torch = torch.tensor(data, requires_grad=True)
    linear_torch = torch.nn.Linear(9, 5)
    relu_torch = torch.nn.ReLU()
    
    linear = Linear(9, 5)
    relu = ReLU()
    with torch.no_grad():
        linear_torch.weight.copy_(
            torch.from_numpy(linear.weights.data.T)
        )
        linear_torch.bias.copy_(
            torch.from_numpy(linear.bias.data).reshape(-1)
        )

    out = relu(linear(X)).sum() + X.sum()
    out_torch = relu_torch(linear_torch(X_torch)).sum() + X_torch.sum()

    out.backward()
    out_torch.backward()

    assert np.allclose(out.data, out_torch.detach().numpy())
    assert np.allclose(X.grad, X_torch.grad.detach().numpy())



@pytest.mark.parametrize("batch_size, num_classes", [
    (1, 5),
    (2, 3),
    (3, 3),
    (8, 4),
    (16, 10),
    (32, 128),
])

def test_cross_entropy(batch_size, num_classes):

    rng = np.random.default_rng(42)

    data = rng.standard_normal(
        (batch_size, num_classes)
    ).astype(np.float32)

    targets = rng.integers(0, num_classes, size=batch_size)

    logits = Tensor(data=data.copy())

    logits_torch = torch.tensor(data, requires_grad=True)

    loss = mce(logits, targets)

    torch_crit = torch.nn.CrossEntropyLoss()
    torch_loss = torch_crit(logits_torch, torch.tensor(targets))

    loss.backward()
    torch_loss.backward()

    assert np.allclose(loss.data, torch_loss.detach().numpy())
    assert np.allclose(logits.grad, logits_torch.grad)

import torch.nn.functional as F

@pytest.mark.parametrize("data, targets", [
    ([[1000, 2000, 3000]], [2]),
    ([[1000, 2000, 3000]], [0]),
    ([[-1000, -2000, -3000]], [2]),
    ([[1000, -1000, 0]], [1]),
    ([[1000, 1000, 1000]], [0]),
    ([[0, 0, 0]], [1]),
    ([[1000, -1000, 0],
      [-1000, 1000, 0]], [0, 2]),
])
def test_mce_numerical_stability(data, targets):

    data = np.array(data, dtype=np.float32)
    targets = np.array(targets)

    logits = Tensor(data=data.copy())
    logits_torch = torch.tensor(data, requires_grad=True)

    loss = mce(logits, targets)
    loss_torch = F.cross_entropy(
        logits_torch, torch.tensor(targets, dtype=torch.long)
    )

    loss.backward()
    loss_torch.backward()

    assert np.isfinite(loss.data).all()
    assert np.isfinite(logits.grad).all()

    np.testing.assert_allclose(
        loss.data, loss_torch.detach().numpy(), atol=1e-5
    )

    np.testing.assert_allclose(
        logits.grad, logits_torch.grad.numpy(), atol=1e-6
    )