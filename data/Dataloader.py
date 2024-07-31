from data.NDX100 import NDX100_Data_Loader
from data.Sines import Sines_Data_Loader
from data.EEG import EEG_Data_Loader
from data.QMUL import QMUL_Data_Loader

import numpy as np
from torch.utils.data import DataLoader
import pdb



class Data_Loader():
    def __init__(self, config):
        # All expperiment share the same support size of 5.
        self.SUPPORT_SIZE = 5
        self.mode = config.mode
        self.device = config.device
        self.init_loader(config = config)
        
    def init_loader(self, config):
        if config.dataset_name == 'NDX100':
            self.loader = NDX100_Data_Loader(config = config)
        elif config.dataset_name == 'sines':
            self.loader = Sines_Data_Loader(config = config)
        elif config.dataset_name == 'EEG':
            self.loader = EEG_Data_Loader(config = config)
        elif config.dataset_name == 'QMUL':
            self.loader = QMUL_Data_Loader(config = config)

    def sample_data(self):
        inputs, labels = self.loader.sample_data()
        inputs, labels = inputs.to(self.device), labels.to(self.device)

        if self.mode == 'train':
            return inputs, labels

        elif self.mode == 'eval':
            idx = np.arange(inputs.shape[0])
            np.random.shuffle(idx)
            idx_supp = np.sort(idx[0 : self.SUPPORT_SIZE])

            ## Evaluating on both support and query data is in-line with NGGP.
            x_supp    = inputs[idx_supp]
            y_supp    = labels[idx_supp]
            x_query   = inputs
            y_query   = labels

            return x_supp, y_supp, x_query, y_query
        # return self.loader.sample_data()
