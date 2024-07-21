from torch import nn
import math
import torch.nn.functional as F
import torch

class ScaledCos(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x):
        return 1/math.sqrt(self.d)*torch.cos(x)


class MLP(nn.Module):
    def __init__(self, config):
        super(MLP, self).__init__()

        last_layer = self._init_last(config)

        self.model = nn.Sequential(
            nn.Linear(1, config.MLP_out_dim),
            nn.ReLU(),
            nn.Linear(config.MLP_out_dim, config.MLP_out_dim),
            last_layer
        )

    def _init_last(self, config):
        if config.final_layer == 'linear':
            last_layer = nn.Identity
        elif config.final_layer == 'spectral_mixture':
            lin = nn.Linear(config.MLP_out_dim, config.MLP_out_dim)
            cos = ScaledCos(config.MLP_out_dim)
            last_layer = nn.Sequential(lin,cos)
        return last_layer
        
    def forward(self, x):
        return self.model(x)

    
