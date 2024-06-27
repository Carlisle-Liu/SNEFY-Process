import torch
import torch.nn as nn
import torch.optim as optim
import configs
from data.qmul_loader import get_batch, train_people, test_people
from io_utils import parse_args_regression, get_resume_file
from methods.DKT_regression import DKT
from methods.feature_transfer_regression import FeatureTransfer
from methods.SNEFY_old import ExactSPModel
import backbone
import os
import numpy as np
from tqdm import tqdm

import pdb

from methods import kernels
import gpytorch

params = parse_args_regression('train_regression')
np.random.seed(params.seed)
torch.manual_seed(params.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

params.checkpoint_dir = '%scheckpoints/%s/' % (configs.save_dir, params.dataset)
if not os.path.isdir(params.checkpoint_dir):
    os.makedirs(params.checkpoint_dir)
params.checkpoint_dir = '%scheckpoints/%s/%s_%s' % (configs.save_dir, params.dataset, params.model, params.method)

bb           = backbone.Conv3().cuda()

likelihood = gpytorch.likelihoods.GaussianLikelihood()
likelihood.noise = 0.05
likelihood.noise_covar.raw_noise.requires_grad_(False)

def snake(z, a=0.5):
    return z + torch.sin(a*z)**2/a

ACT = snake


if params.method=='DKT':
    model = DKT(bb).cuda()
elif params.method=='transfer':
    model = FeatureTransfer(bb).cuda()
elif params.method=='snefy':
    model = ExactSPModel(feature_extractor=bb, likelihood=likelihood, sigma_fun=ACT, 
                         kernel_fun=kernels.snake_kernel, n=256, m=1, d=2916).cuda()
else:
    ValueError('Unrecognised method')

# optimizer = torch.optim.Adam([{'params': model.gp_model.parameters(), 'lr': 0.001},
#                               {'params': model.feature_extractor.parameters(), 'lr': 0.001}])

optimizer = torch.optim.Adam([{'params': model.parameters(), 'lr': 0.001}])

model.train()

# for epoch in range(params.stop_epoch):
#     model.train_loop(epoch, optimizer)

pbar = tqdm(range(params.stop_epoch))

for epoch in pbar:
    loss, mse, noise = model.train_loop(epoch, optimizer)
    pbar.set_postfix({'Loss': loss,
                      'MSE': mse,
                      'Noise': noise})


model.save_checkpoint(params.checkpoint_dir)
