from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view


# TODO:

# conv2d()
# max_pool2d()
# avg_pool2d()
# reshape()
# flatten()
# transpose()
# pad()

class Tensor:

    def __init__(self, data, _children=(), _op='', label=''):

        self.data = np.array(data) if not isinstance(data, np.ndarray) else data # (batch_size, features)
        if self.data.shape == ():
            self.data = np.array([[self.data]])

        self.grad = np.zeros_like(self.data, dtype=np.float64)
        self._prev = set(_children)
        self._op = _op
        self.label = label
        self._backward = lambda: None

    def __repr__(self):

        return f"Tensor(data={self.data})"
    
    def reduce_grad(self, grad: np.ndarray, target_shape):

        while len(grad.shape) > len(target_shape):

            grad = grad.sum(axis=0)

        for i in range(len(target_shape)):
            if target_shape[i] == 1:
                grad = grad.sum(axis=i, keepdims=True)

        return grad
    
    def item(self):

        return self.data.item()
    
    def __add__(self, other: Tensor):

        other = other if isinstance(other, Tensor) else Tensor(other)
        
        out = Tensor(self.data + other.data, (self, other), '+')
        
        def _backward():

            self.grad += self.reduce_grad(out.grad, self.data.shape)
            other.grad += self.reduce_grad(out.grad, other.data.shape)

        out._backward = _backward

        return out

    
    def __getitem__(self, key: int | slice | tuple[int | slice, ...]) -> Tensor: # it works for my purposes
        # python converts [:, t, :] into tuple -> (slice(None), t, slice(None))
        
        out = Tensor(self.data[key], (self, ), "get_item")

        def _backward():
            self.grad[key] += out.grad

        out._backward = _backward

        return out 
    
    def log(self):

        eps = 1e-8
        out = Tensor(np.log(self.data + eps), (self,), 'log')

        def _backward():
            self.grad += (1 / (self.data + eps)) * out.grad

        out._backward = _backward
        return out

    def sqrt(self):

        assert (self.data >= 0).all()
        out = Tensor(np.sqrt(self.data), (self,), 'sqrt')

        def _backward():
            self.grad += out.grad / (2 * out.data)

        out._backward = _backward
        return out

    def mean(self, axis=None):
        
        out = self.sum(axis=axis) / (self.data.shape[axis] if axis is not None else self.data.size)
        return out

    def var(self, axis=None, ddof=0):
        if ddof==0:
            return ((self - self.mean(axis=axis)) ** 2).mean(axis=axis)
        else:
            raise NotImplementedError
        
    def __mul__(self, other: Tensor):

        other = other if isinstance(other, Tensor) else Tensor(other)
    
        out = Tensor(self.data * other.data, (self, other), '*')

        def _backward():

            self.grad += self.reduce_grad(other.data * out.grad, self.grad.shape)
            other.grad += self.reduce_grad(self.data * out.grad, other.grad.shape)

        out._backward = _backward

        return out
    
    def __rmul__(self, other):

        return self * other
    
    def __matmul__(self, other: Tensor):
        
        other = other if isinstance(other, Tensor) else Tensor(other) # other -> (n, 1) (weights)

        out = Tensor(self.data @ other.data, (self, other), "@")
        # swapaxes i cala ta logika mam na idroo napisane! Basically 3 wymiar komplikuje sprawa, 
        # wtedy trzeba jedynie zamienic 2 ostatnie ze soba bo batch to 3 wymiar.
        # w numpy mnozenie macierzy gdy batche sa z przodu so iterpretowane jako niezalezne mnozenie macierzy 
        # tyle razy ile wynosi batch_size
        def _backward():
            batch_self_grad = out.grad @ np.swapaxes(other.data, -1, -2) # X.grad
            batch_other_grad = np.swapaxes(self.data, -1, -2) @ out.grad  
            other.grad += self.reduce_grad(batch_other_grad, other.grad.shape)
            self.grad += self.reduce_grad(batch_self_grad, self.grad.shape)
        out._backward = _backward

        return out
    
    def reshape(self, size: tuple[int, ...]):

        assert isinstance(size, tuple)

        out = Tensor(self.data.reshape(size), (self, ), "reshape")

        def _backward():
            self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward

        return out

    def flatten(self):

        return self.reshape((self.data.shape[0], -1))

    def pad(self, p: tuple[int, int] = (1, 1)):

        assert isinstance(p, tuple) and len(p) == 2
        ph, pw = p

        assert ph >= 0 and pw >= 0

        h_end = -ph if ph > 0 else None
        w_end = -pw if pw > 0 else None

        new_X = np.zeros(
            (*self.data.shape[:-2],
            self.data.shape[-2] + 2 * ph,
            self.data.shape[-1] + 2 * pw),
            dtype=self.data.dtype
        )

        new_X[..., ph:h_end, pw:w_end] = self.data

        out = Tensor(new_X, (self,), "pad")

        def _backward():
            self.grad += out.grad[..., ph:h_end, pw:w_end]

        out._backward = _backward

        return out

    def max_pool2d(self: Tensor, size: int) -> Tensor:
        # this method works only for square size kernels
        assert isinstance(size, int)
        B, C, H, W = self.data.shape
        im2col_rep = self.im2col((size, size), stride=size) # (B, Hout*Wout, C*kh*kw)

        step1 = im2col_rep.data.reshape(B, -1, C, size**2)
        max_indices = np.argmax(step1, axis=-1, keepdims=True) # max value within kernel window representation (rows)

        values = np.take_along_axis(step1, max_indices, axis=-1)

        H_out = (H - size) // size + 1
        W_out = (W - size) // size + 1
        values = values.transpose(0, 2, 1, 3).squeeze(-1).reshape(B, C, H_out, W_out)
        out = Tensor(values, (im2col_rep, ), "max_pooling2d") 

        def _backward():    
            contributions = np.zeros_like(step1, dtype=np.float64)
            upstream = out.grad.reshape(B, C, -1)
            upstream = upstream.transpose(0, 2, 1)[..., None] # nie wstawia None tylko dodaje nowy wymiar
            # nie musze liczyc self.grad bo juz jest liczony w self.im2col
            np.put_along_axis(contributions, max_indices, upstream, axis=-1)
            im2col_rep.grad += contributions.reshape(im2col_rep.data.shape)
        out._backward = _backward

        return out

    def im2col(self, ker_spatial_size: tuple[int, int] = (1, 1), stride=1) -> Tensor:

        indices = np.arange(0, np.prod(list(self.data.shape))).reshape(self.data.shape)
        y = sliding_window_view(self.data, ker_spatial_size, axis=(-2, -1))
        y = y[:, :, ::stride, ::stride, :, :]
        y = y.transpose(0,2,3,1,4,5)
        y = y.reshape(y.shape[0], y.shape[1]*y.shape[2], -1) # B first
        indices = sliding_window_view(indices, ker_spatial_size, axis=(-2, -1))
        indices = indices[:, :, ::stride, ::stride, :, :]
        indices = indices.transpose(0,2,3,1,4,5)
        indices = indices.reshape(indices.shape[0], indices.shape[1]*indices.shape[2], -1) # B first
        out = Tensor(y, (self, ), "im2col")

        def _backward():    
            contributions = np.zeros(self.data.size, dtype=np.float64)
            np.add.at(contributions, indices.ravel(), out.grad.ravel())
            self.grad += contributions.reshape(self.data.shape)

        out._backward = _backward

        return out

    def conv2d(self, other: Tensor, stride: int=1, padding: tuple[int, ...]=(1, 1)): # other means kernel

        B, C_in, H, W = self.data.shape
        C_out, C_kernel, kh, kw = other.data.shape
        ph, pw = padding

        assert C_in == C_kernel
        assert ph >= 0 and pw >= 0
        assert H + 2 * ph >= kh and W + 2 * pw >= kw
        assert stride > 0

        H_out = (H + 2 * ph - kh) // stride + 1
        W_out = (W + 2 * pw - kw) // stride + 1

        padded = self.pad(padding)

        im2col_rep = padded.im2col((other.data.shape[-2], other.data.shape[-1]), stride)

        other_reshaped = other.reshape((other.data.shape[0], -1)).transpose()

        mat_multiplied = im2col_rep.__matmul__(other_reshaped)

        out = mat_multiplied.reshape((self.data.shape[0], H_out, W_out, -1)).transpose((0, -1, 1, 2))
        
        return out

    def transpose(self, axes: tuple[int, ...]=None): # w numpy .T odwraca kolejnosc wszystkich osi

        if axes is None:

            out = Tensor(self.data.T, (self, ), "transpose")
            def _backward():
                        self.grad += out.grad.T
            
            out._backward = _backward

        else: 
            assert len(self.data.shape) == len(axes)
            assert np.array(axes).all() >= -1
            axes = list(axes)
            if -1 in axes:
                axes[axes.index(-1)] = max(axes) + 1

            out = Tensor(self.data.transpose(axes), (self, ), "transpose")

            inverse_axes = np.argsort(axes)
            def _backward():

                self.grad += out.grad.transpose(inverse_axes)

            out._backward = _backward

        return out
        
    def __pow__(self, other):

        assert isinstance(other, (int, float))

        out = Tensor(self.data**other, (self, ), f"**{other}")

        def _backward():

            self.grad += other * (self.data**(other-1)) * out.grad
        
        out._backward = _backward
        return out
    
    def __truediv__(self, other):
        
        return self * other**-1
    
    def relu(self):

        out = Tensor(np.where(self.data < 0, 0, self.data), (self,), 'ReLU')

        def _backward():
            self.grad += np.where(self.data < 0, 0, 1) * out.grad
        out._backward = _backward

        return out
    
    def tanh(self):
        
        t = np.tanh(self.data)
        out = Tensor(t, (self, ), "tanh")

        def _backward():
            self.grad += (np.ones_like(self.data) - (t**2)) * out.grad
        
        out._backward = _backward
            
        return out
    
    def sigmoid(self):

        n = self.data
        t = 1 / (1 + np.exp(-n))
        out = Tensor(t, (self, ), "sigmoid")

        def _backward():
            self.grad += t * (np.ones_like(self.data) - t) * out.grad
        
        out._backward = _backward

        return out
    
    def exp(self):

        n = self.data
        t = np.exp(n)
        out = Tensor(t, (self, ), "exp")

        def _backward():

            self.grad += t * out.grad

        out._backward = _backward

        return out
    
    def backward(self):
        # iterative approach to topological order:

        topo = []
        visited = set()
        topo_set = set()
        stack = [self]
        while stack:
            node = stack[-1]
            if node in visited:
                if node not in topo_set:
                    topo.append(node)
                topo_set.add(node)
                stack.pop()

            else:
                visited.add(node)
                for child in node._prev:
                    stack.append(child)

        self.grad = np.ones_like(self.data)

        for node in reversed(topo):
            node._backward()

    def sum(self, axis=None):

        if axis is not None:
            out = Tensor(np.sum(self.data, axis=axis, keepdims=True), (self, ), f"sum, axis={axis}")
        
            def _backward():
                self.grad += np.broadcast_to(out.grad, self.data.shape)

            out._backward = _backward

            return out
        
        out = Tensor(np.sum(self.data), (self, ), 'sum')

        def _backward():
            self.grad += np.ones_like(self.data) * out.grad
        
        out._backward = _backward

        return out

    def __radd__(self, other: Tensor):

        return self + other

    def __rsub__(self, other: Tensor):
        
        return -self + other

    def __sub__(self, other: Tensor):
        
        return self + (-1 * other)

    def __neg__(self):
        return self * -1

