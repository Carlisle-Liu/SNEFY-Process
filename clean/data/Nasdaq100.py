import pandas as pd
import torch
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

import pdb

class Nasdaq100(Dataset):
    def __init__(self, config,
                 data_dir = "../../SNEFY-Process/filelists/Nasdaq_100/nasdaq100_padding.csv", 
                 normalise = None, 
                 partition = "train",
                 in_range = True,
                 window = 10):
        
        self.in_range   = config.in_range
        self.mode       = config.mode
        self.window     = config.window
        self.query_num  = config.query_num

    def init_data(self, config):
        idx = 'NDX' if config.in_range else 'YHOO'
        test_ratio = 0.3 if config.in_range else 1.0
        data = pd.read_csv(config.data_dir, usecols = ['YHOO', 'NDX']).fillna(-1)
        if config.normalise_data:
            scaler = preprocessing.MinMaxScaler()
            data = scaler.fit_transform(data)
        train_set, test_set = train_test_split(data[idx],
                                               test_size = test_ratio,
                                               random_state = 42,
                                               shuffle = False)
        if self.mode == 'train':
            self.data = train_set 
        elif self.mode == 'eval':
            self.data = test_set

    def __len__(self):
        return len(self.data) - (5 + 1) * self.window

    def __getitem__(self, idx):
        inputs = range(idx, idx + self.query_num * self.window, self.query_num)
        labels = self.data.iloc[inputs].values
        return torch.FloatTensor(inputs), torch.FloatTensor(labels)

        

