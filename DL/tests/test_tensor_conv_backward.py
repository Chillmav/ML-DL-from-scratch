import pytest
from DL.structures.tensor import Tensor
import numpy as np
import torch

@pytest.mark.parametrize("shape, kernel_size, out_channels, stride, padding", [
    # Single channel, single filter
    ((1, 1, 5, 5), (3, 3), 1, 1, (1, 1)),

    # Multiple input and output channels
    ((1, 3, 10, 10), (3, 3), 8, 1, (2, 2)),

    # Multiple batches
    ((4, 3, 12, 12), (3, 3), 8, 1, (1, 1)),

    # Stride 2
    ((2, 3, 8, 8), (2, 2), 4, 2, (1, 1)),

    # Rectangular kernel
    ((1, 1, 7, 9), (2, 3), 2, 1, (2, 2)),

    # Rectangular kernel with stride 2
    ((2, 3, 10, 12), (3, 5), 4, 2, (1, 1)),

    # 1x1 convolution
    ((2, 16, 8, 8), (1, 1), 32, 1, (2, 2)),

    # Kernel equal to input dimensions
    ((1, 3, 5, 5), (5, 5), 2, 1, (1, 1)),

    # Larger batch
    ((8, 16, 16, 16), (3, 3), 32, 1, (2, 2)),
])

@pytest.mark.parametrize("loss_function", [
    "sum",
    "weighted_sum"
])

def test_conv2d_backward(shape, kernel_size, out_channels, stride, padding, loss_function):

    B, C_in, H, W = shape

    X = np.random.rand(B, C_in, H, W)
    K = np.random.rand(out_channels, C_in, kernel_size[0], kernel_size[1])
    X_tensor = Tensor(X.copy())
    K_tensor = Tensor(K.copy())
    X_torch_tensor = torch.tensor(X.copy(), requires_grad=True, dtype=torch.float64)
    K_torch_tensor = torch.tensor(K.copy(), requires_grad=True, dtype=torch.float64)

    Y_tensor = X_tensor.conv2d(K_tensor, stride=stride, padding=padding)
    Y_torch_tensor = torch.nn.functional.conv2d(X_torch_tensor, K_torch_tensor, stride=stride, padding=padding)

    # Backward
    if loss_function == "sum":

        Y_tensor.sum().backward()
        Y_torch_tensor.sum().backward()

    elif loss_function == "weighted_sum":
        W = np.random.rand(*Y_tensor.data.shape)
        (Y_tensor * W).sum().backward()
        (Y_torch_tensor * torch.tensor(W)).sum().backward()

    np.testing.assert_allclose(
        X_tensor.grad,
        X_torch_tensor.grad.numpy(),
        rtol=1e-6,
        atol=1e-8
    )
    np.testing.assert_allclose(
        K_tensor.grad,
        K_torch_tensor.grad.numpy(),
        rtol=1e-6,
        atol=1e-8
    )

@pytest.mark.parametrize("shape, kernel_size, out_channels, padding, stride", [
    # Single channel, single filter
    ((1, 1, 5, 5), (3, 3), 1, (1, 1), 1),

    # Multiple input and output channels
    ((1, 3, 10, 10), (3, 3), 8, (2, 2), 1),

    # Multiple batches
    ((4, 3, 12, 12), (3, 3), 8, (1, 1), 1),

    # Stride 2
    ((2, 3, 8, 8), (2, 2), 4, (1, 1), 2),

    # 1x1 convolution
    ((2, 16, 8, 8), (1, 1), 32, (1, 1), 1),

    # Kernel equal to input dimensions
    ((1, 3, 5, 5), (5, 5), 2, (2, 2), 1),

    # Larger batch
    ((8, 16, 16, 16), (3, 3), 32, (2, 2), 1),
])
@pytest.mark.parametrize("loss_function", [
    "sum",
    "weighted_sum"
])

def test_conv_layer_backward(shape, kernel_size, out_channels, stride, padding, loss_function):
    # pad => conv2d => ReLU => maxPool

    B, C_in, H, W = shape
    
    X = np.random.rand(B, C_in, H, W)
    K = np.random.rand(out_channels, C_in, kernel_size[0], kernel_size[1])

    X_tensor = Tensor(X.copy())
    K_tensor = Tensor(K.copy())

    X_torch_tensor = torch.tensor(X.copy(), dtype=torch.float64, requires_grad=True)
    K_torch_tensor = torch.tensor(K.copy(), dtype=torch.float64, requires_grad=True)

    X_conv = X_tensor.conv2d(K_tensor, stride, padding=padding)
    X_relu = X_conv.relu()
    Y_tensor = X_relu.max_pool2d(kernel_size[0])

    Y_torch_tensor = torch.nn.functional.max_pool2d(
    torch.relu(
        torch.nn.functional.conv2d(
            X_torch_tensor,
            K_torch_tensor,
            stride=stride,
            padding=padding
        )
    ),
    kernel_size=kernel_size[0],
    stride=kernel_size[0]
)

    # Backward
    if loss_function == "sum":

        Y_tensor.sum().backward()
        Y_torch_tensor.sum().backward()

    elif loss_function == "weighted_sum":
        W = np.random.rand(*Y_tensor.data.shape)
        (Y_tensor * W).sum().backward()
        (Y_torch_tensor * torch.tensor(W)).sum().backward()
        
    np.testing.assert_allclose(
    Y_tensor.data,
    Y_torch_tensor.detach().numpy(),
    rtol=1e-6,
    atol=1e-8
)
    np.testing.assert_allclose(
        X_tensor.grad,
        X_torch_tensor.grad.numpy(),
        rtol=1e-5,
        atol=1e-6
    )
    np.testing.assert_allclose(
        K_tensor.grad,
        K_torch_tensor.grad.numpy(),
        rtol=1e-5,
        atol=1e-6
    )


import torch
from DL.structures.layers.layers import BatchNorm2D

@pytest.mark.parametrize("shape", [
    ((2, 10, 5, 5)),
    ((3, 30, 10, 20)),
    ((100, 10, 30, 40)),
    ((50, 64, 10, 20))
])

@pytest.mark.parametrize("loss_function", [
    "sum",
    "weighted_sum"
])

def test_batchnorm2d_backward(shape, loss_function):

    B, C, H, W = shape
    rng = np.random.default_rng(42)
    data = rng.random(shape)

    X = Tensor(data)
    X_torch = torch.tensor(data, requires_grad=True)
    
    bn_torch = torch.nn.BatchNorm2d(
        num_features=C,
        eps=1e-6,
        momentum=0.1
    ).double()

    bn = BatchNorm2D(C, 1-0.1)

    Y_torch = bn_torch(X_torch)
    Y = bn(X)

    # Backward
    if loss_function == "sum":

        Y.sum().backward()
        Y_torch.sum().backward()

    elif loss_function == "weighted_sum":
        W = rng.random(Y.data.shape)
        (Y * W).sum().backward()
        (Y_torch * torch.tensor(W)).sum().backward()

    np.testing.assert_allclose(
        Y.data,
        Y_torch.detach().numpy(),
        rtol=1e-6,
        atol=1e-8
    )
    np.testing.assert_allclose(
        X.grad,
        X_torch.grad.numpy(),
        rtol=1e-5,
        atol=1e-6
    )
    np.testing.assert_allclose(
    bn.weights.grad.flatten(),
    bn_torch.weight.grad.numpy(),
    rtol=1e-5,
    atol=1e-6
    )

    np.testing.assert_allclose(
        bn.bias.grad.flatten(),
        bn_torch.bias.grad.numpy(),
        rtol=1e-5,
        atol=1e-6
    )
