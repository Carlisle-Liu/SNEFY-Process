import torch
import os
from utility.utility import setup_seed

from model.SNEFY_Process import ExactSPModel
from model.model_loader import model_loader
from io_utils import parse_args
from utility.wandb_utils import init_wandb, finish_wandb


if __name__ == '__main__':
    config = parse_args()
    print(config)
    setup_seed(config.seed)
    init_wandb(config)

    model = model_loader(config = config)
    optimiser = torch.optim.Adam(model.parameters(), lr = 1e-3, weight_decay = config.weight_decay)

    if config.train_model:
        model.train(optimiser = optimiser, config = config)


    if config.dataset_name in ['sines', 'mixed_noise_sines', 'NDX100', 'EEG', 'Power']:
        model.config.in_range = True
        model.evaluate(model_name = config.exp_name)
        config.in_range = False
        model.evaluate(model_name = config.exp_name)
    else:
        model.evaluate(model_name = config.exp_name)

    finish_wandb(config)
