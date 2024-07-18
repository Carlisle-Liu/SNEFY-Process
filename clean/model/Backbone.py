from torch import nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, config):
        super(MLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(1, config.MLP_out_dim),
            nn.ReLU(),
            nn.Linear(config.MLP_out_dim, config.MLP_out_dim)
        )
        
    def forward(self, x):
        return self.model(x)