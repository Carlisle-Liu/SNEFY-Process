import torch
import numpy as np
import pdb
import os

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.append('../')
from io_utils import parse_args


TRAIN_PERSON = ['DennisPNoGlassesGrey', 'JohnGrey', 'SimonBGrey', 'SeanGGrey', 'DanJGrey',
                'AdamBGrey', 'JackGrey', 'RichardHGrey', 'YongminYGrey', 'TomKGrey',
                'PaulVGrey', 'DennisPGrey', 'CarlaBGrey', 'JamieSGrey', 'KateSGrey',
                'DerekCGrey', 'KatherineWGrey', 'ColinPGrey', 'SueWGrey', 'GrahamWGrey',
                'KrystynaNGrey', 'SeanGNoGlassesGrey', 'KeithCGrey', 'HeatherLGrey']
TEST_PERSON  = ['RichardBGrey', 'TasosHGrey', 'SarahLGrey', 'AndreeaVGrey', 'YogeshRGrey']




class QMUL_Data_Loader():
    def __init__(self, config):
        self.config = config
        self.batch_size = 1
        self.loader = iter(DataLoader(dataset = QMUL_Dataset(config = config), 
                                      batch_size = self.batch_size, 
                                      shuffle = True))
        # self.support_size = config.support_size
        # self.mode = config.mode
        # self.device = config.device

    def sample_data(self):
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

        # inputs = inputs.to(self.device)
        # labels = labels.to(self.device)

        # if self.mode == 'train':
        #     return inputs, labels
        # elif self.mode == 'eval':
        #     idx = np.arange(self.dataset.query_num)
        #     np.random.shuffle(idx)
        #     idx_supp = np.sort(idx[0 : self.support_size])

        #     ## Evaluating on both support and query data is in-line with NGGP.
        #     x_supp    = inputs[idx_supp]
        #     y_supp    = labels[idx_supp]
        #     x_query   = inputs
        #     y_query   = labels
        #     return x_supp, y_supp, x_query, y_query


class QMUL_Dataset(Dataset):
    def __init__(self, config):
        self.data_dir = config.QMUL_data_dir
        self.mode = config.mode
        self.in_range = config.in_range
        self.setup_setting()
        self.transform = transforms.Compose([transforms.ToTensor()])

    def setup_setting(self):
        self.query_num = 19
        if self.mode == 'train':
            self.data = TRAIN_PERSON
            if self.in_range == False:
                self.query_num = 10
        elif self.mode == 'eval':
            self.data = TEST_PERSON

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        amp = np.random.uniform(-3, 3)
        phase = np.random.uniform(-5, 5)

        idx = np.arange(self.query_num)
        wave = amp * np.sin(phase + idx)
        angles = idx * 10
        pitches = np.ndarray.round((wave + 3) * 10 + 60, -1)
        pitches = pitches.astype(np.int64)

        name = self.data[index]

        faces = []

        for i in range(self.query_num):
            file_name = '_'.join((name[:-4], str(pitches[i]).zfill(3), str(angles[i]).zfill(3))) + '.jpg'
            file_path = os.path.join(self.data_dir, name, file_name)
            img = Image.open(file_path).convert('RGB')
            img = self.transform(img)
            faces.append(img)

        pitches_norm = 2 * ((pitches - 60.0) / (120.0 - 60.0)) - 1
        pitches_norm = pitches_norm.astype(np.float32)

        inputs = torch.stack(faces)
        labels = torch.from_numpy(pitches_norm)

        return inputs, labels




# if __name__ == '__main__':
#     config = parse_args()
#     dloader = QMUL_Loader(config = config)
#     x, y = dloader.sample_data()




