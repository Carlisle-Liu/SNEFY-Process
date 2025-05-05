from torch import nn
import math
import torch

class ScaledCos(nn.Module):
    """A scaled cosine activation function."""
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x):
        return 1. / math.sqrt(self.d) * torch.cos(x)

class Last_Layer(nn.Module):
    """
    Final layer of the feature extractor (backbone) of the SNEFY Process.

    Params:
    -------
    final_layer (str): determines whether to apply identity or scaled cosine activation function
                       to mimic linear or mixture spectral kernel on the features.
    """
    def __init__(self, config):
        super(Last_Layer, self).__init__()
        self.layer = nn.Sequential()

        if config.SN_final_layer == 'linear':
            self.layer.append(nn.Identity())
        elif config.SN_final_layer == 'spectral':
            self.layer.append(ScaledCos(config.data_dim))

    def forward(self, x):
        return self.layer(x)


class MLP(nn.Module):
    """2-layer MLP feature extractor."""
    def __init__(self, config):
        super(MLP, self).__init__()

        if config.Backbone == 'None':
            self.model = nn.Sequential(nn.Identity())
        else:
            self.model = nn.Sequential(
                nn.Linear(1, config.data_dim),
                nn.ReLU(),
                nn.Linear(config.data_dim, config.data_dim)
            )

            # Final activation function based on the model.
            if config.model == 'SP':
                self.model.append(Last_Layer(config))
            else:
                self.model.append(nn.ReLU())
        
    def forward(self, x):
        return self.model(x)

    
class Conv3(nn.Module):
    "3-layer CNN feature extractor."
    def __init__(self, config) -> None:
        super(Conv3, self).__init__()
        
        self.model = nn.Sequential(
            nn.Conv2d(3,  36, kernel_size = 3, stride = 2, dilation = 2),
            nn.ReLU(),
            nn.Conv2d(36, 36, kernel_size = 3, stride = 2, dilation = 2),
            nn.ReLU(),
            nn.Conv2d(36, 36, kernel_size = 3, stride = 2, dilation = 2)
        )

        # Final activation function based on the model.
        if config.model == 'SP':
            self.model.append(Last_Layer(config))
        else:
            self.model.append(nn.ReLU())
    
    def forward(self, x):
        out = self.model(x)
        out = out.view(out.shape[0], -1)
        return out
