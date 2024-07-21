import torch
import random
import numpy as np


def setup_seed(seed):
    torch.manual_seed(seed)
    # random.seed(seed)
    np.random.seed(seed)