import pandas as pd
import torch
import os
import numpy as np

from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from data.base import BaseDataLoader


class EEG_Data_Loader(BaseDataLoader):
    """EEG Dataloader."""
    def make_dataset(self):
        return EEG_Dataset(config = self.config)


class EEG_Dataset(Dataset):
    def __init__(self, config):
        # Dataset attributes.
        self.WINDOW     = 10
        self.QUERY_NUM  = 10
        self.COLUMN     = 'Unnamed: 15'
        self.TEST_RATIO = 0.3

        # Dataset parameters.
        self.in_range   = config.in_range
        self.mode       = config.mode
        self.data_dir   = config.EEG_data_dir
        self.file_name  = "A001SB1_1.csv" if self.in_range else "A003SB1_1.csv"

        self.init_data()

    def init_data(self):
        # Load in-range or out-of-range data.
        data = pd.read_csv(os.path.join(self.data_dir, self.file_name), usecols = [self.COLUMN]).fillna(-1)

        # Min-Max normalise the raw data.
        scaler = preprocessing.MinMaxScaler()
        data = scaler.fit_transform(data)
        
        # Choose the train or validation set based on the mode.
        if self.in_range:
            train_set, test_set = train_test_split(data, test_size = self.TEST_RATIO, shuffle = False)
            if self.mode == 'eval':
                self.data = test_set
            elif self.mode == 'train':
                self.data = train_set
        else:
            self.data = data


    def __len__(self):
        """Returns the dataset size."""
        return len(self.data) - self.QUERY_NUM * self.WINDOW - self.WINDOW

    def __getitem__(self, idx):
        """Sample a sequence of data with a fixed length (self.QUERY_NUM) and a fixed interval (self.WINDOW).
        Params
        ------
        idx (int): index of the data;

        Returns
        -------
        inputs (torch.Tensor):   - size: [self.QUERY_NUM, 1];   - type: torch.float32;
        labels (torch.Tensor):   - size: [1];                   - type: torch.float32;
        """
        inputs = range(idx, idx + self.QUERY_NUM * self.WINDOW, self.WINDOW)
        labels = self.data[inputs]
        inputs = torch.FloatTensor(inputs).unsqueeze(1)
        labels = torch.FloatTensor(labels).squeeze(1)
        
        return inputs, labels

    