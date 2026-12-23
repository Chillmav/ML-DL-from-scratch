from DL.structures.tensor import Tensor
import numpy as np


def mce(logits: Tensor, target: np.ndarray): # multiclass cross-entropy
    """Logits are assumed to be of shape (B, C)
    Targets are assumed to be of shape (B, )"""

    # logits = np.array([
    #     [2.0, 1.0, 3.0],
    #     [4.0, 2.0, 1.0]
    # ])

    # targets = np.array([2, 0])
    num_classes = logits.data.shape[-1]
    targets_one_hot = Tensor(np.eye(num_classes)[target])
    shifted = logits - np.max(logits.data, axis=1, keepdims=True)
    log_softmax = shifted.exp().sum(axis=1).log()
    loss = - (targets_one_hot * (shifted - log_softmax)).sum() / logits.data.shape[0]

    return loss

# logits = Tensor(np.array([
#         [2.0, 1.0, 3.0],
#         [4.0, 2.0, 1.0]
#     ]))

# targets = np.array([2, 0])

# loss = MCE(logits, targets)

# loss.backward()

# print(logits.grad)