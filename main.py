import torch
import os
from utility.utility import setup_seed

from model.SNEFY_Process import ExactSPModel, VariationalSPModel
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



    # if config.train_model == True:
    #     model.train(config = config)

    # if not config.variational:
    #     SP = ExactSPModel(config)
    #     optimizer = torch.optim.Adam([{'params': SP.Base_GP_Model.parameters(), 'lr': 1e-3},
    #                                   {'params': SP.Backbone.parameters(), 'lr': 1e-3},
    #                                   {'params': SP.SquareNet.parameters(), 'lr': 1e-3}])
    # else:
    #     SP = VariationalSPModel(config)
    #     optimizer = torch.optim.Adam(SP.parameters())

    # if config.train_model == True:
    #     SP.train(optimiser = optimizer, config = config)

    # setup_seed(config.eval_seed)

    # config.mode = 'eval'
    # config.in_range = True
    # SP.eval(config = config)
    # config.in_range = False
    # SP.eval(config = config)



