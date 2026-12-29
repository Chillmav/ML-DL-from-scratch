from DL.structures.tensor import Tensor
import numpy as np

class Adam:

    def __init__(self, params: list[Tensor], lr=0.001,
                 betas=(0.9, 0.999), eps=1e-8, alpha=0):
        """Each parameter has its own first_moment and second_moment"""
        self.params = params
        self.lr = lr
        self.beta1 = betas[0]
        self.beta2 = betas[1]
        self.eps = eps
        self.alpha=alpha
        self.first_moment = []
        for param in params:
            self.first_moment.append(np.zeros_like(param.data))
        self.second_moment = [
            m.copy() for m in self.first_moment
        ]
        self.t = 0

    def step(self):

        self.t += 1
        assert self.lr > 0

        if self.alpha != 0: # l2 regularization
            for param in self.params:
                param.grad = param.grad + self.alpha * param.data

        for i, param in enumerate(self.params):
            assert self.first_moment[i].shape == param.grad.shape

            # exponentially moving averages
            self.first_moment[i] = self.beta1*self.first_moment[i] + (1-self.beta1)*param.grad
            self.second_moment[i] = self.beta2*self.second_moment[i] + (1-self.beta2)*(param.grad**2)

            # bias correction
            m1_estimation = self.first_moment[i] / (1 - self.beta1**self.t)
            m2_estimation = self.second_moment[i] / (1 - self.beta2**self.t)

            param.data -= self.lr * m1_estimation / (np.sqrt(m2_estimation) + self.eps)

        return self.params
    


class AdamW:
    pass


# params = [
#     Tensor(data=np.array([
#         [0.5, -0.3, 0.8],
#         [0.1,  0.4, -0.2]
#     ], dtype=np.float32)),

#     Tensor(data=np.array([
#         0.1, -0.2, 0.3
#     ], dtype=np.float32))
# ]

# params[0].grad = np.array([
#     [0.2, -0.1, 0.3],
#     [-0.4, 0.5, -0.6]
# ], dtype=np.float32)

# params[1].grad = np.array([
#     0.05, -0.1, 0.2
# ], dtype=np.float32)

# optimizer = Adam(params, lr=0.01)

# print(optimizer.first_moment)
# # optimizer.step()

# # for param in params:
# #     print(param.data)