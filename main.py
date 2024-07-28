import torch
import pdb
from utility.utility import setup_seed

from model.SNEFY_Process import ExactSPModel, VariationalSPModel
from io_utils import parse_args


if __name__ == '__main__':
    config = parse_args()
    print(config)

    setup_seed(config.train_seed)

    if not config.variational:
        SP = ExactSPModel(config)
        optimizer = torch.optim.Adam([{'params': SP.Base_GP_Model.parameters(), 'lr': 1e-3},
                                      {'params': SP.Backbone.parameters(), 'lr': 1e-3},
                                      {'params': SP.SquareNet.parameters(), 'lr': 1e-3}])
    else:
        SP = VariationalSPModel(config)
        optimizer = torch.optim.Adam(SP.parameters())

    if config.train_model == True:
        SP.train(optimiser = optimizer, config = config)

    setup_seed(config.eval_seed)

    config.mode = 'eval'
    config.in_range = True
    SP.eval(config = config)
    config.in_range = False
    SP.eval(config = config)



