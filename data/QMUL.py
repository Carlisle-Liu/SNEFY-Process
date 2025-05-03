import torch
import os
import numpy as np

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


TRAIN_PERSON = ['DennisPNoGlassesGrey', 'JohnGrey', 'SimonBGrey', 'SeanGGrey', 'DanJGrey',
                'AdamBGrey', 'JackGrey', 'RichardHGrey', 'YongminYGrey', 'TomKGrey',
                'PaulVGrey', 'DennisPGrey', 'CarlaBGrey', 'JamieSGrey', 'KateSGrey',
                'DerekCGrey', 'KatherineWGrey', 'ColinPGrey', 'SueWGrey', 'GrahamWGrey',
                'KrystynaNGrey', 'SeanGNoGlassesGrey', 'KeithCGrey', 'HeatherLGrey']
TEST_PERSON  = ['RichardBGrey', 'TasosHGrey', 'SarahLGrey', 'AndreeaVGrey', 'YogeshRGrey']


class QMUL_Data_Loader():
    """QMUL Dataloader."""
    def __init__(self, config):
        # Dataloader attribute.
        self.batch_size = 1

        # Dataloder parameter.
        self.config = config

        # Setup dataloader.
        self.loader = iter(DataLoader(dataset = QMUL_Dataset(config = config), 
                                      batch_size = self.batch_size, 
                                      shuffle = True))

    def sample_data(self):
        """Sample a batch of data.
        Returns:
        --------
        inputs (torch.Tensor):   -size: [QMUL_Dataset.query_num, 3, 100, 100];   -dtype: torch.float32;
        labels (torch.Tensor):   -size: [QMUL_Dataset.query_num];                -dtype: torch.float32;
        """
        try:
            inputs, labels = next(self.loader)
        except StopIteration:
            self.loader= iter(DataLoader(dataset = QMUL_Dataset(config = self.config), 
                                         batch_size = self.batch_size, 
                                         shuffle = True))
            inputs, labels = next(self.loader)

        inputs = inputs.squeeze(0)
        labels = labels.squeeze(0)

        return inputs, labels


class QMUL_Dataset(Dataset):
    """QMUL Dataset."""
    def __init__(self, config):
        # Dataset parameters.
        self.data_dir = config.QMUL_data_dir
        self.mode = config.mode
        self.in_range = config.in_range
        self.setup_setting()
        self.transform = transforms.Compose([transforms.ToTensor()])

    def setup_setting(self):
        """Setup number of query images and data source for training and in-range and out-of-range evaluation."""
        self.QUERY_NUM = 19
        if self.mode == 'train':
            self.data = TRAIN_PERSON
            if self.in_range == False:
                self.QUERY_NUM = 10
        elif self.mode == 'eval' or self.mode == 'valid':
            self.data = TEST_PERSON

    def __len__(self):
        """Returns the number of train/test person in the dataset."""
        return len(self.data)
    
    def __getitem__(self, index):
        """Sample a sequence of images from the same person following a smooth head trajectory.
        Params
        ------
        index (int): index of the person;

        Returns
        -------
        inputs (torch.Tensor):   - size: [self.QUERY_NUM, 3, 100, 100];   - type: torch.float32;
        labels (torch.Tensor):   - size: [self.QUERY_NUM];                - type: torch.float32;
        """

        # Sample a smooth head trajectory.
        amp     = np.random.uniform(-3, 3)
        phase   = np.random.uniform(-5, 5)

        idx     = np.arange(self.QUERY_NUM)
        wave    = amp * np.sin(phase + idx)
        angles  = idx * 10
        pitches = np.ndarray.round((wave + 3) * 10 + 60, -1)
        pitches = pitches.astype(np.int64)

        # Select the person with the given index.
        name = self.data[index]
        faces = []

        # Sample a sequence of images following the sampled head trajectory.
        for i in range(self.QUERY_NUM):
            file_name = '_'.join((name[:-4], str(pitches[i]).zfill(3), str(angles[i]).zfill(3))) + '.jpg'
            file_path = os.path.join(self.data_dir, name, file_name)
            img = Image.open(file_path).convert('RGB')
            img = self.transform(img)
            faces.append(img)

        # Normalise the labels extracted from the file name.
        pitches_norm = 2 * ((pitches - 60.0) / (120.0 - 60.0)) - 1
        pitches_norm = pitches_norm.astype(np.float32)

        inputs = torch.stack(faces)
        labels = torch.from_numpy(pitches_norm)

        return inputs, labels

