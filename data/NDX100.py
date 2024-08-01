import pandas as pd
import torch

from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader


class NDX100_Data_Loader():
    """NDX100 Dataloader."""
    def __init__(self, config):
        # Dataset parameters
        self.config      = config
        self.batch_size  = 10 if config.mode == 'train' else 200

        # Setup the NDX100 dataset for loader.
        self.data_loader = iter(DataLoader(dataset = NDX100_Dataset(config = config),
                                           batch_size = self.batch_size,
                                           shuffle = True,
                                           drop_last = True))


    def sample_data(self):
        """Sample a batch of data.
        Returns:
        --------
        inputs (torch.Tensor):   -size: [self.batch_size, 1];   -type: torch.float32;
        labels (torch.Tensor):   -size: [self.batch_size];      -type: torch.float32;
        """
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
    """NDX100 Dataset."""
    def __init__(self, config):
        # Dataset attributes.
        self.TEST_RATIO = 0.3
        self.INDEX      = 'NDX'

        # Dataset parameters.
        self.data_dir   = config.NDX100_data_dir
        self.in_range   = config.in_range
        self.mode       = config.mode

        self.init_data(config = config)


    def init_data(self):
        """Initialise the NDX100 dataset."""
        data = pd.read_csv(self.data_dir, usecols = [self.INDEX]).fillna(-1)

        # Mix-Max normalise the raw data.
        scaler = preprocessing.MinMaxScaler()
        data = scaler.fit_transform(data)

        # Select the corresponding data for training or in-range/out-of-range evaluation.
        train_set, test_set = train_test_split(data, test_size = self.TEST_RATIO, shuffle = False)
        if self.mode == 'train':
            self.data = train_set 
        elif self.mode == 'eval':
            if self.in_range:
                self.data = train_set
            else:
                self.data = data

        # Setup for the __len__() function of the Dataset.
        self.num = self.data.shape[0]

    def __len__(self):
        """
        Returns
        -------
        self.num (int): dataset size
        """
        return self.num

    def __getitem__(self, idx):
        """Sample the data at the provided index.
        Params
        ------
        idx (int): index of the data;

        Returns
        -------
        inputs (torch.Tensor):   - size: [1];   - type: torch.float32;
        labels (torch.Tensor):   - size: [1];   - type: torch.float32;
        """
        labels = torch.FloatTensor(self.data[idx])
        inputs = torch.FloatTensor([idx])
        return inputs, labels
