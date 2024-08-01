import pandas as pd
import torch
import numpy as np

from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

import sys
sys.path.append('../')
from io_utils import parse_args
import pdb



class EEG_Data_Loader():
    def __init__(self, config):
        self.dataset = EEG_Dataset(config = config)
        self.data_iterator = iter(torch.utils.data.DataLoader(self.dataset,
                                                              batch_size = 1,
                                                              shuffle = True))
        self.support_size = config.support_size
        self.mode = config.mode
        self.query_num = config.NDX100_query_num
        self.device = config.device
        
    def sample_data(self):
        try:
            inputs, labels = next(self.data_iterator)
        except StopIteration:
            self.data_iterator = iter(torch.utils.data.DataLoader(self.dataset,
                                                                  batch_size = 1,
                                                                  shuffle = True))
            inputs, labels = next(self.data_iterator)
        inputs = inputs.squeeze(0).to(self.device)
        labels = labels.squeeze(0).to(self.device)

        if self.mode == 'train':
            return inputs, labels
        elif self.mode == 'eval':
            idx = np.arange(self.query_num)
            np.random.shuffle(idx)
            idx_supp = np.sort(idx[0 : self.support_size])

            ## Evaluating on both support and query data is in-line with NGGP.
            x_supp    = inputs[idx_supp]
            y_supp    = labels[idx_supp]
            x_query   = inputs
            y_query   = labels
            return x_supp, y_supp, x_query, y_query



class EEG_Dataset(Dataset):
    def __init__(self, config):
        self.in_range   = config.in_range
        self.mode       = config.mode
        self.window     = config.EEG_window
        self.query_num  = config.EEG_query_num
        self.column     = 'Unnamed: 15'
        self.init_data(config = config)

    def init_data(self, config):
        scaler = preprocessing.MinMaxScaler()
        # Load raw data.
        if self.in_range:
            data = pd.read_csv(config.EEG_data_dir_in, usecols = [self.column]).fillna(-1)
        else:
            data = pd.read_csv(config.EEG_data_dir_out, usecols = [self.column]).fillna(-1)
            
        self.num = data.shape[0]
        data = scaler.fit_transform(data)
        
        train_set, test_set = train_test_split(data, test_size = config.EEG_test_ratio, shuffle = False)
        if self.mode == 'train':
            self.data = train_set
        elif self.mode == 'eval':
            self.data = test_set

    def __len__(self):
        return len(self.data) - self.query_num * self.window - self.window

    def __getitem__(self, idx):
        inputs = range(idx, idx + self.query_num * self.window, self.window)
        labels = self.data[inputs]
        inputs = torch.FloatTensor(inputs).unsqueeze(1)
        labels = torch.FloatTensor(labels).squeeze(1)

        # Normalise the data point index.
        inputs = inputs / self.num
        
        return inputs, labels

        

# if __name__ == '__main__':
#     config = parse_args()
#     data = EEG(config = config)
#     pdb.set_trace()