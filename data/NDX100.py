import pandas as pd
import torch

from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from data.base import BaseDataLoader


class NDX100_Data_Loader(BaseDataLoader):
    """NDX100 Dataloader."""
    def make_dataset(self):
        return NDX100_Dataset(config = self.config)


class NDX100_Dataset(Dataset):
    """
    NDX100 Dataset.
    """
    def __init__(self, config):
        """
        Initialise the NDX100 dataset.
        """
        # Dataset attributes.
        self.WINDOW     = 10
        self.QUERY_NUM  = 10
        self.TEST_RATIO = 0.3
        
        # Dataset parameters.
        self.data_dir   = config.NDX100_data_dir
        self.in_range   = config.in_range
        self.mode       = config.mode
        self.init_data(config = config)

    def init_data(self, config):
        """
        Load the raw data.
        """
        # Load in-range or out-of-range data.
        idx = 'NDX' if self.in_range else 'YHOO'
        data = pd.read_csv(self.data_dir, usecols = [idx]).fillna(-1)

        # Min-Max normalise the raw data.
        scaler = preprocessing.MinMaxScaler()
        data = scaler.fit_transform(data)

        if self.in_range:
            train_set, test_set = train_test_split(data, test_size = self.TEST_RATIO, shuffle = False)
            if self.mode == 'train':
                self.data = train_set
            elif self.mode == 'eval':
                self.data = test_set
        else:
            self.data = data


    def __len__(self):
        """
        Returns:
            int: size of the dataset.
        """
        return len(self.data) - self.QUERY_NUM * self.WINDOW - self.WINDOW


    def __getitem__(self, idx):
        """
        Sample a sequence of data with a fixed length (self.QUERY_NUM) and a fixed interval (self.WINDOW).

        Args:
            int (idx): index of the data.

        Returns:
            torch.Tensor (inputs):   - size: [self.QUERY_NUM, 1];   - type: torch.float32.
            torch.Tensor (labels):   - size: [self.QUERY_NUM];      - type: torch.float32.
        """
        inputs = range(idx, idx + self.QUERY_NUM * self.WINDOW, self.WINDOW)
        labels = self.data[inputs]
        inputs = torch.FloatTensor(inputs).unsqueeze(1)
        labels = torch.FloatTensor(labels).squeeze(1)
        
        return inputs, labels
