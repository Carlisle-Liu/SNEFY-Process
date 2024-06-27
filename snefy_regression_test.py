import torch
import torch.nn as nn
import torch.optim as optim
import configs
from data.qmul_loader import get_batch, train_people, test_people
from io_utils import parse_args_regression, get_resume_file
from methods.DKT_regression import DKT
from methods.feature_transfer_regression import FeatureTransfer
import backbone
import numpy as np

import gpytorch
from methods.SNEFY_old import ExactSPModel
from methods import kernels
from tqdm import tqdm

params = parse_args_regression('test_regression')
np.random.seed(params.seed)
torch.manual_seed(params.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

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
    optimizer = None
elif params.method=='transfer':
    model = FeatureTransfer(bb).cuda()
    optimizer = optim.Adam([{'params':model.parameters(),'lr':0.001}])
elif params.method=='snefy':
    model = ExactSPModel(feature_extractor=bb, likelihood=likelihood, sigma_fun=ACT, 
                         kernel_fun=kernels.snake_kernel, n=256, m=1, d=2916).cuda()
    optimizer = optim.Adam([{'params':model.parameters(),'lr':0.001}])
else:
    ValueError('Unrecognised method')

model.load_checkpoint(params.checkpoint_dir)

mse_mean_list = []
mse_var_list  = []
nll_mean_list = []
nll_var_list  = []
# for epoch in range(params.n_test_epochs):
#     mse = float(model.test_loop(params.n_support, optimizer).cpu().detach().numpy())
#     mse_list.append(mse)

# print("-------------------")
# print("Average MSE: " + str(
# np.mean(mse_list)) + " +- " + str(np.std(mse_list)))
# print("-------------------")

pbar = tqdm(range(21))
for seed in pbar:
    np.random.seed(seed)
    torch.manual_seed(seed)
    mse_seed_list = []
    nll_seed_list = []
    for epoch in range(params.n_test_epochs):
        # mse, nll = float(model.test_loop(params.n_support, optimizer).cpu().detach().numpy())
        mse, nll = model.test_loop(params.n_support, optimizer)
        mse = float(mse.cpu().detach().numpy())
        nll = float(nll.cpu().detach().numpy())
        mse_seed_list.append(mse)
        nll_seed_list.append(nll)
    
    mse_mean_list.append(np.mean(mse_seed_list))
    mse_var_list.append(np.std(mse_seed_list))
    nll_mean_list.append(np.mean(nll_seed_list))
    nll_var_list.append(np.std(nll_seed_list))

print("------------------------------")
print("MSE Results - Average: {} +- {}".format(np.mean(mse_mean_list), np.mean(mse_var_list)))
print("MSE Results - Best:    {} +- {}".format(np.min(mse_mean_list), mse_var_list[np.argmin(mse_mean_list)]))
print("MSE Results - Worst:   {} +- {}".format(np.max(mse_mean_list), mse_var_list[np.argmax(mse_mean_list)]))
print("------------------------------")

print("------------------------------")
print("NLL Results - Average: {} +- {}".format(np.mean(nll_mean_list), np.mean(nll_var_list)))
print("NLL Results - Best:    {} +- {}".format(np.min(nll_mean_list), mse_var_list[np.argmin(nll_mean_list)]))
print("NLL Results - Worst:   {} +- {}".format(np.max(nll_mean_list), mse_var_list[np.argmax(nll_mean_list)]))
print("------------------------------")