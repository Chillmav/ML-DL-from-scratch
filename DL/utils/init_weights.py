from DL.structures.tensor import Tensor
import numpy as np

def init_weights_linear(c_in: int, c_out: int, with_bias: bool=True) -> tuple[Tensor, Tensor] | Tensor:
    
    weights = Tensor(
        np.random.randn(c_in, c_out) * np.sqrt(2 / c_in)
    )

    if with_bias:

        bias = Tensor(np.zeros((1, c_out)))

        return weights, bias

    else:
        return weights

def init_weights_conv(
    c_in: int,
    c_out: int,
    kernel_size: tuple[int, int]
) -> tuple[Tensor, Tensor]:

    kh, kw = kernel_size
    fan_in = c_in * kh * kw

    weights = Tensor(
        np.random.randn(c_out, c_in, kh, kw) * np.sqrt(2 / fan_in)
    )
    bias = Tensor(np.zeros((1, c_out, 1, 1)))

    return weights, bias

def init_grads_linear(c_in: int, c_out: int) -> tuple[np.ndarray, np.ndarray]:
    weights = np.random.randn(c_in, c_out) * np.sqrt(2 / c_in)
    
    bias = np.zeros((1, c_out))

    return weights, bias


def init_grads_conv(
    c_in: int,
    c_out: int,
    kernel_size: tuple[int, int]
) -> tuple[Tensor, Tensor]:

    kh, kw = kernel_size
    fan_in = c_in * kh * kw

    weights = np.random.randn(c_out, c_in, kh, kw) * np.sqrt(2 / fan_in)
    
    bias = np.zeros((1, c_out, 1, 1))

    return weights, bias

def zero_grad_linear(c_in:int, c_out:int, with_bias=True) -> tuple[np.ndarray, np.ndarray] | np.ndarray:

    weights = np.zeros((c_in, c_out))

    if with_bias:
        bias = np.zeros((1, c_out))
        return weights, bias
    else:
        return weights
    

def zero_grad_conv(c_in:int, c_out:int, kernel_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:


    kh, kw = kernel_size

    weights = np.zeros((c_out, c_in, kh, kw))
    
    bias = np.zeros((1, c_out, 1, 1))

    return weights, bias
