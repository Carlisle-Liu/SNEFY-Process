from model.SNEFY_Process import ExactSPModel
from model.DKT import DKT
from model.NGGP import NGGP


def model_loader(config):
    if config.model == 'SP':
        return ExactSPModel(config = config)
    elif config.model == 'DKT':
        return DKT(config = config)
    elif config.model == 'NGGP':
        return NGGP(config = config)
