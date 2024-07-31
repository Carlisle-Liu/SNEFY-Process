import pandas as pd
import torch
import numpy as np

from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

# import sys
# sys.path.append('../')
# from io_utils import parse_args
import pdb


class NDX100_Data_Loader():
    def __init__(self, config):
        self.config      = config
        self.batch_size  = 10 if config.mode == 'train' else 200
        self.data_loader = iter(DataLoader(dataset = NDX100_Dataset(config = config),
                                           batch_size = self.batch_size,
                                           shuffle = True,
                                           drop_last = True))


    def sample_data(self):
        try:
            inputs, labels = next(self.data_loader)
        except StopIteration:
            self.data_loader = iter(DataLoader(dataset = NDX100_Dataset(config = self.config),
                                               batch_size = self.batch_size,
                                               shuffle = True,
                                               drop_last = True))
            inputs, labels = next(self.data_loader)
        
        labels = labels.squeeze(1)
        return inputs, labels
    

class NDX100_Dataset(Dataset):
    def __init__(self, config):
        self.TEST_RATIO = 0.3
        self.INDEX      = 'NDX'
        self.in_range   = config.in_range
        self.mode       = config.mode
        self.init_data(config = config)


    def init_data(self, config):
        data = pd.read_csv(config.NDX100_data_dir, usecols = [self.INDEX]).fillna(-1)
        scaler = preprocessing.MinMaxScaler()
        data = scaler.fit_transform(data)

        # Select the train/test data based on the mode.
        train_set, test_set = train_test_split(data, test_size = self.TEST_RATIO, shuffle = False)
        if self.mode == 'train':
            self.data = train_set 
        elif self.mode == 'eval':
            if config.in_range:
                self.data = train_set
            else:
                self.data = data

        # Setup for the __len__() function of the Dataset.
        self.num = self.data.shape[0]

    def __len__(self):
        return self.num

    def __getitem__(self, idx):
        labels = torch.FloatTensor(self.data[idx])
        inputs = torch.FloatTensor([idx])
        return inputs, labels


        

# if __name__ == '__main__':
#     config = parse_args()
#     Loader = nasdaq_data_loader(config = config)
#     inputs, labels = Loader.sample_data()