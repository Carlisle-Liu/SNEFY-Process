import torch
import torch.nn as nn
import torch.nn.functional as F

from CNF_lib.layers import cond_layers


class ODE_Net_C(nn.Module):
    def __init__(self, config):
        super(ODE_Net_C, self).__init__()
        BASE_LAYER    = cond_layers.ConcatSquashLinear
        DIM_LATENT    = 32
        DIM_OUT       = 1
        DIM_IN        = 1

        dim_context = config.data_dim

        self.non_linearity = nn.Tanh()
        self.layer_1 = BASE_LAYER(dim_in = DIM_IN,     dim_out = DIM_LATENT, dim_c = dim_context)
        self.layer_2 = BASE_LAYER(dim_in = DIM_LATENT, dim_out = DIM_LATENT, dim_c = dim_context)
        self.layer_3 = BASE_LAYER(dim_in = DIM_LATENT, dim_out = DIM_OUT,    dim_c = dim_context)

    def forward(self, context, y):
        dx = y
        dx = self.layer_1(context, dx)
        dx = self.non_linearity(dx)
        dx = self.layer_2(context, dx)
        dx = self.non_linearity(dx)
        dx = self.layer_3(context, dx)
        return dx
        