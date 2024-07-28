from data.NDX100 import nasdaq_data_loader
from data.Sines import sines_data_loader
from data.EEG import EEG_data_loader
from data.QMUL import QMUL_data_loader



class Data_Loader():
    def __init__(self, config):
        self.init_loader(config = config)
        
    def init_loader(self, config):
        if config.dataset_name == 'NDX100':
            self.loader = nasdaq_data_loader(config = config)
        elif config.dataset_name == 'sines':
            self.loader = sines_data_loader(config = config)
        elif config.dataset_name == 'EEG':
            self.loader = EEG_data_loader(config = config)
        elif config.dataset_name == 'QMUL':
            self.loader = QMUL_data_loader(config = config)
        
        
    def sample_data(self):
        return self.loader.sample_data()
