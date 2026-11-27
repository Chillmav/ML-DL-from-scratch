from DL.structures.tensor import Tensor
import numpy as np

X = Tensor(np.random.rand(10, 4, 5, 5))
gamma = Tensor(np.random.rand(1, 4, 1, 1))

print(X.mean(axis=0).mean(axis=2).mean(axis=3).data.shape)