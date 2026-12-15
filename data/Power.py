import pandas as pd
import numpy as np
import torch
import os

from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

import pdb

class Power_Data_Loader():
    """
    Power Dataloader.
    """
    def __init__(self, config):
        # Dataloader attributes.
        self.BATCH_SIZE = 1

        # Dataloader parameters.
        self.config = config

        # Optional dedicated RNG for batch-order, decoupled from the global
        # (model-init) seed. When config.data_seed is None the loader falls back
        # to the global RNG, reproducing the original coupled behaviour exactly.
        _ds = getattr(config, "data_seed", None)
        self._gen = torch.Generator().manual_seed(int(_ds)) if _ds is not None else None

        # Setup the Power (NGGP) dataset for the data loader.
        self.data_loader = iter(DataLoader(dataset    = Power_Dataset(config = config),
                                           batch_size = self.BATCH_SIZE,
                                           shuffle    = True,
                                           generator  = self._gen))
        
    def sample_data(self):
        """
        Sample a batch of data.

        Returns:
            torch.Tensor (inputs):   -size: [10, 1];   -type: torch.float32;
            torch.Tensor (labels):   -size: [10];      -type: torch.float32;
        """
        try:
            inputs, labels = next(self.data_loader)
        except StopIteration:
            self.data_loader = iter(DataLoader(dataset    = Power_Dataset(config = self.config),
                                               batch_size = self.BATCH_SIZE,
                                               shuffle    = True,
                                               generator  = self._gen))
            inputs, labels = next(self.data_loader)
        inputs = inputs.squeeze(0)
        labels = labels.squeeze(0)

        return inputs, labels



class Power_Dataset(Dataset):
    def __init__(self, config):
        # Dataset attributes.
        self.WINDOW     = 10
        self.QUERY_NUM  = 10
        self.TEST_RATIO = 0.5
        self.COLUMN     = "Sub_metering_3"
        self.DATA_SIZE  = 144000

        # Dataset parameters.
        self.in_range   = config.in_range
        self.mode       = config.mode
        self.data_dir   = config.Power_data_dir

        self.init_data()

    def init_data(self):
        # Load in-range or out-of-range data.
        data = pd.read_csv(self.data_dir, sep = ";", usecols = [self.COLUMN]).fillna(-1)

        # Min-Max normalise the raw data.
        scaler = preprocessing.MinMaxScaler()
        data = scaler.fit_transform(data)
        
        # Choose the train or validation set based on the mode.
        # train_set, test_set = train_test_split(data, test_size = self.TEST_RATIO, shuffle = False)
        
        # self.data = train_set if self.in_range else test_test

        # if self.in_range:
        #     train_set, test_set = train_test_split(data, test_size = self.TEST_RATIO, shuffle = False)
        #     if self.mode == 'eval':
        #         self.data = test_set
        #     elif self.mode == 'train':
        #         self.data = train_set
        # else:
        #     self.data = data

        train_set, test_set = train_test_split(data, test_size = self.TEST_RATIO, shuffle = False)
        if self.in_range:
            self.data = train_set
        else:
            self.data = test_set



    def __len__(self):
        """Returns the dataset size."""
        return len(self.data) - self.QUERY_NUM * self.WINDOW - self.WINDOW

    def __getitem__(self, idx):
        """
        Sample a sequence of data with a fixed length (self.QUERY_NUM) and a fixed interval (self.WINDOW).

        Args:
            int (idx): starting index to sample the data sequence.

        Returns:
            torch.Tensor (inputs):   - size: [self.QUERY_NUM, 1];   - type: torch.float32;
            torch.Tensor (labels):   - size: [1];                   - type: torch.float32;
        """
        inputs = range(idx, idx + self.QUERY_NUM * self.WINDOW, self.WINDOW)
        labels = self.data[inputs]
        inputs = torch.FloatTensor(inputs).unsqueeze(1)
        labels = torch.FloatTensor(labels).squeeze(1)
        
        return inputs, labels


# if __name__ == '__main__':
#     data_dir = "./dataset/Power"
#     file_name = "household_power_consumption.txt"
#     data = pd.read_csv(os.path.join(data_dir, file_name), 
#                        sep = ";", 
#                        nrows = 144000,
#                        usecols = ["Sub_metering_3"])

#     pdb.set_trace()
    