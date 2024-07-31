from model.SNEFY_Process import ExactSPModel
from model.DKT import DKT


def model_loader(config):
    if config.model_name == 'SP':
        return ExactSPModel(config = config)
    elif config.model_name == 'DKT':
        return DKT(config = config)
