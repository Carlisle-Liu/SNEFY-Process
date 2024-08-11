from model.SNEFY_Process import ExactSPModel
from model.DKT import DKT


def model_loader(config):
    if config.model == 'SP':
        return ExactSPModel(config = config)
    elif config.model == 'DKT':
        return DKT(config = config)
