from DL.structures.layers.nn import Sequential
import numpy as np


def clip_gradients(model: Sequential, gradient_clip_val: float) -> None:


    """Created to address exploding gradients, especially in vanilla rnn architecture,
    call it after backward and before updating parameters.
    """
    assert gradient_clip_val > 0

    params = model.parameters()
    grad_norm = np.sqrt(np.sum([np.sum(p.grad**2) for p in params]))

    if grad_norm == 0:
        return
    
    scale = min(1, gradient_clip_val/grad_norm)

    for param in params:
        param.grad *= scale

