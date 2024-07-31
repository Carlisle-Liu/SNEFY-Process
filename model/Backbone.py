from torch import nn
import math
import torch

class ScaledCos(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.scale = torch.nn.Parameter(torch.Tensor([1.]))

    def forward(self, x):
        return self.scale / math.sqrt(self.d) * torch.cos(x)

class Last_Layer(nn.Module):
    def __init__(self, config):
        super(Last_Layer, self).__init__()
        self.layer = nn.Sequential()

        if config.dataset_name in ['QMUL']:
            self.final_layer_in_dim = 2916
            self.layer.append(nn.Linear(self.final_layer_in_dim,
                config.data_dim)) # Uses a conv layer, so need another linear
            # to step down data dimensions
        elif config.dataset_name in ['sines', 'NDX100', 'EEG']:
            self.final_layer_in_dim = config.data_dim

        if config.final_layer == 'linear':
            self.layer.append(nn.Identity())
        elif config.final_layer == 'spectral_mixture':
            self.layer.append(ScaledCos(config.data_dim))
            """
            self.layer = nn.Sequential(
                nn.Linear(self.final_layer_in_dim, config.data_dim),
                ScaledCos(config.data_dim)
            )
            """

    def forward(self, x):
        return self.layer(x)


class MLP(nn.Module):
    def __init__(self, config):
        super(MLP, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(1, config.data_dim),
            nn.ReLU(),
            nn.Linear(config.data_dim, config.data_dim),
            # nn.ReLU(),
        )

        if config.model_name == 'SP':
            self.model.append(ScaledCos(config.data_dim))
        elif config.model_name == 'DKT':
            self.model.append(nn.ReLU())
        
    def forward(self, x):
        return self.model(x)

    
class Conv3(nn.Module):
    def __init__(self, config) -> None:
        super(Conv3, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(3,  36, kernel_size = 3, stride = 2, dilation = 2),
            nn.ReLU(),
            nn.Conv2d(36, 36, kernel_size = 3, stride = 2, dilation = 2),
            nn.ReLU(),
            nn.Conv2d(36, 36, kernel_size = 3, stride = 2, dilation = 2),
            nn.ReLU(),
        )

        # self.last_layer = Last_Layer(config = config)
        if config.model_name == 'SP':
            self.model.append(ScaledCos(config.data_dim))
    
    def forward(self, x):
        out = self.conv(x)
        out = out.view(out.shape[0], -1)
        # out = self.last_layer(out)
        return out
