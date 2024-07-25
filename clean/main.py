import torch
import pdb

from model.SNEFY_Process import ExactSPModel
from io_utils import parse_args


if __name__ == '__main__':
    config = parse_args()
    print(config)

    SP = ExactSPModel(config)
    optimizer = torch.optim.Adam([{'params': SP.Base_GP_Model.parameters(), 'lr': 1e-3},
                                  {'params': SP.Backbone.parameters(), 'lr': 1e-3},
                                  {'params': SP.SquareNet.parameters(), 'lr': 1e-3}])

    if config.train_model == True:
        SP.train(optimiser = optimizer, config = config)



    config.mode = 'eval'
    config.in_range = True
    SP.eval(config = config)
    config.in_range = False
    SP.eval(config = config)



