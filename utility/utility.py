import torch
import random
import numpy as np


def setup_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

def squared_error(f, y):
    """
    Return the 

    f is num_samples samples of the prediction, which is an M dimensional vector.
    y is the target regression label, which is an M dimensional vector.

    Inputs:
        f - (num_samples, M)
        y - (M,)
    Output:
        (num_samples, M), where the ith row is (f[i] - y)**2
    """
    return (f - y) ** 2

def gaussian_log_likelihood(f, y):
    var = 0.1
    k = y.shape[0]
    return -1 / (2 * var) * (f - y)**2 - 1 / 2 * np.log(var) - 1/2 * np.log(2 * np.pi)

