from DL.structures.tensor import Tensor
import numpy as np
import pytest


@pytest.mark.parametrize("shape, kernel_size, out_channels, stride, padding", [
    ((1, 1, 5, 5), (3, 3), 1, 1, (1, 1)),
    ((1, 3, 10, 10), (3, 3), 8, 1, (2, 2)),
    ((2, 3, 8, 8), (2, 2), 4, 2, (3, 3)),
    ((1, 1, 7, 9), (2, 3), 2, 1, (1, 1)),
])
def test_conv2d(shape, kernel_size, out_channels, stride, padding):
    rng = np.random.default_rng(42)

    data = rng.random(shape)
    B, C, H, W = shape
    kh, kw = kernel_size
    ph, pw = padding

    kernel = rng.random((out_channels, C, kh, kw))

    H_out = (H + 2 * ph - kh) // stride + 1
    W_out = (W + 2 * pw - kw) // stride + 1

    expected = np.empty((B, out_channels, H_out, W_out))
    padded_data = np.pad(
    data,
    ((0, 0), (0, 0), (ph, ph), (pw, pw)),
    mode="constant",
    constant_values=0
    )
    for b in range(B):
        for h in range(H_out):
            for w in range(W_out):
                window = padded_data[
                    b,
                    :,
                    h * stride:h * stride + kh,
                    w * stride:w * stride + kw
                ]

                expected[b, :, h, w] = (
                    window.flatten() @ kernel.reshape(out_channels, -1).T
                )

    actual = Tensor(data).conv2d(Tensor(kernel), stride=stride, padding=padding).data

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

@pytest.mark.parametrize("left, right", [
    
    # 2D: Square matrices
    (np.full((3, 3), 2), np.full((3, 3), 3)),

    # 2D: Rectangular matrices
    (np.ones((3, 5)), np.ones((5, 4))),

    # 2D: Matrix multiplication with different dimensions
    (np.random.randn(10, 20), np.random.randn(20, 5)),

    # 2D: Matrix @ column vector
    (np.ones((5, 3)), np.ones((3, 1))),

    # 2D: Row vector @ matrix
    (np.ones((1, 5)), np.ones((5, 3))),

    # 2D: Single element matrices
    (np.array([[2.0]]), np.array([[3.0]])),

    # 3D: Batched matrix multiplication
    (np.ones((10, 3, 5)), np.ones((10, 5, 4))),

    # 3D: Batch broadcasting
    (np.ones((10, 3, 5)), np.ones((1, 5, 4))),

    # 4D: Multiple batch dimensions
    (np.ones((2, 3, 4, 5)), np.ones((2, 3, 5, 6))),

    # 4D: Broadcasting batch dimensions
    (np.ones((2, 1, 4, 5)), np.ones((1, 3, 5, 6))),

    # 4D: Matrix multiplication with different batch dimensions
    (np.ones((5, 3, 10, 20)), np.ones((1, 3, 20, 15))),

    # 2D @ 3D: Broadcasting 2D matrix across batches
    (np.ones((3, 5)), np.ones((10, 5, 4))),

    # 3D @ 2D: Broadcasting 2D matrix across batches
    (np.ones((10, 3, 5)), np.ones((5, 4))),

    # Identity matrix
    (np.random.randn(5, 5), np.eye(5)),

    # Zero matrix
    (np.random.randn(5, 5), np.zeros((5, 5))),

    # Negative values
    (np.full((3, 4), -2), np.full((4, 2), 3)),
])

def test_matmul(left, right):
    expected = left @ right
    actual = (Tensor(left) @ Tensor(right)).data

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)