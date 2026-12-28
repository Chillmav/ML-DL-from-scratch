from typing import OrderedDict
from DL.structures.tensor import Tensor
from DL.utils.init_weights import init_weights_linear, init_weights_conv, \
init_grads_conv, init_grads_linear, zero_grad_conv, zero_grad_linear
import numpy as np
from DL.structures.layers.nn import Module


# from DL.structures.tensor import Tensor
# import numpy as np

# # def mce(y_real, logits: Tensor): # Multiclass Cross Entropy

# #     shifted = logits - np.max(logits.data, axis=1, keepdims=True)
# #     log_sum_exp = shifted.exp().sum(axis=1).log() # keepdims in tensor
# #     log_softmax = shifted - log_sum_exp

# #     loss = -(y_real * log_softmax).sum() / y_real.data.shape[0]
    
# #     return loss


class Linear(Module):

    def __init__(self, c_in, c_out):
        super().__init__()
        self.c_in, self.c_out = c_in, c_out
        self.weights, self.bias = init_weights_linear(c_in, c_out)
        self.has_parameters = True

    def forward(self, X: Tensor):

        if not isinstance(X, Tensor):
            if isinstance(X, np.ndarray):
                X = Tensor(X)
            else:
                raise ValueError

        return X @ self.weights + self.bias

    def parameters(self):

        return [self.weights, self.bias]

    def zero_grad(self):

        self.weights.grad, self.bias.grad = zero_grad_linear(self.c_in, self.c_out)

class ReLU(Module):
        
    def __init__(self):
        super().__init__()
        self.has_parameters = False
    def forward(self, X: Tensor):

        if not isinstance(X, Tensor):
            if isinstance(X, np.ndarray):
                X = Tensor(X)
            else:
                raise ValueError

        return X.relu()

class Tanh(Module):

    def __init__(self):
        super().__init__()
        self.has_parameters = False
    def forward(self, X: Tensor):

        if not isinstance(X, Tensor):
            if isinstance(X, np.ndarray):
                X = Tensor(X)
            else:
                raise ValueError

        return X.tanh()
    
class MaxPool2d(Module):

    def __init__(self, size:int):
        super().__init__()
        self.size = size
        self.has_parameters = False
    def forward(self, X: Tensor):

        if not isinstance(X, Tensor):
            if isinstance(X, np.ndarray):
                X = Tensor(X)
            else:
                raise ValueError

        return X.max_pool2d(self.size)

class Conv2d(Module):

    def __init__(self, c_in: int, c_out: int, kernel_size: tuple[int, int], padding: tuple[int, int], stride:int):

        super().__init__()
        self.c_in, self.c_out, self.kernel_size = c_in, c_out, kernel_size
        self.weights, self.bias = init_weights_conv(c_in, c_out, kernel_size)
        self.padding = padding
        self.stride = stride
        self.has_parameters = True

    def forward(self, X) -> Tensor:

        if not isinstance(X, Tensor):
            if isinstance(X, np.ndarray):
                X = Tensor(X)
            else:
                raise ValueError

        return X.conv2d(self.weights, self.stride, self.padding) + self.bias

    def parameters(self):
        
        return [self.weights, self.bias]
    
    def zero_grad(self):

        self.weights.grad, self.bias.grad = zero_grad_conv(self.c_in, self.c_out, self.kernel_size)

class Flatten(Module):

    def __init__(self):
        super().__init__()
        self.has_parameters = False

    def forward(self, X) -> Tensor:

        if not isinstance(X, Tensor):
            if isinstance(X, np.ndarray):
                X = Tensor(X)
            else:
                raise ValueError
            
        return X.flatten()

class BatchNorm1D(Module):

    def __init__(self, d: int, beta: float=0.9):

        super().__init__()
        self.d = d
        self.has_parameters = True
        self.running_mean = np.zeros(self.d)
        self.running_var = np.ones(self.d)
        self.beta = beta
        self.inference = False
        self.weights, self.bias = Tensor(np.ones(self.d)), Tensor(np.zeros(self.d))

    def forward(self, X) -> Tensor:

        if not isinstance(X, Tensor):
            if isinstance(X, np.ndarray):
                X = Tensor(X)
            else:
                raise ValueError
        assert len(X.data.shape) == 2
        # X.data.shape = (B, D)
        eps = 1e-6
        if not self.inference:
            batch_mean = X.mean(axis=0)
            batch_var = X.var(axis=0)
            self.running_mean = self.beta * self.running_mean + (1-self.beta) * batch_mean.data
            self.running_var = self.beta * self.running_var + (1-self.beta) * batch_var.data
            return (X - batch_mean) * self.weights / (batch_var + eps).sqrt() + self.bias
        else:
            return (X - self.running_mean) * self.weights / np.sqrt(self.running_var + eps) + self.bias

    def parameters(self):
        
        return [self.weights, self.bias]
    
    def zero_grad(self):

        self.weights.grad, self.bias.grad = np.zeros((self.d)), np.zeros((self.d))

class BatchNorm2D(Module):

    def __init__(self, c: int, beta: float=0.9):

        super().__init__()
        self.c = c
        self.has_parameters = True
        self.running_mean = np.zeros((1, self.c, 1, 1))
        self.running_var = np.ones((1, self.c, 1, 1))
        self.beta = beta
        self.inference = False
        self.weights, self.bias = Tensor(np.ones((1, self.c, 1, 1))), Tensor(np.zeros((1, self.c, 1, 1)))

    def forward(self, X) -> Tensor:

        if not isinstance(X, Tensor):
            if isinstance(X, np.ndarray):
                X = Tensor(X)
            else:
                raise ValueError
        assert len(X.data.shape) == 4
        # X.data.shape = (B, C, H, W)
        eps = 1e-6

        if not self.inference:
            batch_mean = X.mean(axis=0).mean(axis=2).mean(axis=3)
            batch_var = ((X - batch_mean)**2).mean(axis=0).mean(axis=2).mean(axis=3)
            self.running_mean = self.beta * self.running_mean + (1-self.beta) * batch_mean.data
            self.running_var = self.beta * self.running_var + (1-self.beta) * batch_var.data
            return (X - batch_mean) * self.weights / (batch_var + eps).sqrt() + self.bias
        else:
            return (X - self.running_mean) * self.weights / np.sqrt(self.running_std + eps) + self.bias

    def parameters(self):
        
        return [self.weights, self.bias]
    
    def zero_grad(self):

        self.weights.grad, self.bias.grad = np.zeros((1, self.c, 1, 1)), np.zeros((1, self.c, 1, 1))


class RNNCell(Module): # one timestep

    def __init__(self, c_in:int, c_out:int, non_linearity='tanh'):
        super().__init__()

        self.c_in = c_in
        self.c_out = c_out
        self.W_xh, self.b_h = init_weights_linear(c_in, c_out, with_bias=True)
        self.W_hh = init_weights_linear(c_out, c_out, with_bias=False)
        self.non_linearity = non_linearity
        self.has_parameters = True
    def forward(self, X, state) -> Tensor: # out: state at the next timestep

        if not isinstance(X, Tensor):

            if isinstance(X, np.ndarray):
                X = Tensor(X)
            else:
                raise ValueError

        if state is None:

            state = Tensor(np.zeros((X.data.shape[0], self.c_out)))

        else:

            if not isinstance(state, Tensor):
                if isinstance(state, np.ndarray):
                    state = Tensor(state)
                else:
                    raise ValueError
                
        assert len(X.data.shape) == 2 # (batch_size, num_inputs)

        # Logic:
        if self.non_linearity.lower() == "tanh":
            out = (X @ self.W_xh + state @ self.W_hh + self.b_h).tanh()

        elif self.non_linearity.lower() == "relu":
            out = (X @ self.W_xh + state @ self.W_hh + self.b_h).relu()

        elif self.non_linearity.lower() == "sigmoid":
            out = (X @ self.W_xh + state @ self.W_hh + self.b_h).sigmoid()

        else:

            raise ValueError(
                f"Unsupported non_linearity: {self.non_linearity!r}. Expected 'tanh', 'relu' or 'sigmoid'."
            )
        
        return out

    def parameters(self):
        
        return [self.W_xh, self.W_hh, self.b_h]

    def zero_grad(self):

        self.W_xh.grad = zero_grad_linear(self.c_in, self.c_out, with_bias=False)
        self.W_hh.grad, self.b_h.grad = zero_grad_linear(self.c_out, self.c_out, with_bias=True)

class RNN(Module):

    def __init__(self, rnn_cell: RNNCell):

        super().__init__()
        self.rnn_cell = rnn_cell
        self.has_parameters = True
        
    def forward(self, X: Tensor) -> tuple[list[Tensor], Tensor]:

        if not isinstance(X, Tensor):

            if isinstance(X, np.ndarray):
                X = Tensor(X)
            else:
                raise ValueError

        assert len(X.data.shape) == 3 # (B, T, D)

        if X.data.shape[1] == 0:
            raise ValueError("X must contain at least one timestep")
        
        B, T, D = X.data.shape

        outputs = []
        state = None

        for t in range(T):
            state = self.rnn_cell(X[:, t, :], state)
            outputs.append(state)

        return outputs, state

    def parameters(self):

        return self.rnn_cell.parameters()

    def zero_grad(self):

        self.rnn_cell.zero_grad()
        
        