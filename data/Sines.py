import torch
import numpy as np


class Sines_Data_Loader():
    def __init__(self, config):
        self.batch_size = 10 if config.mode == 'train' else 200
        self.dataset = Sine_Dataset(config = config, batch_size = self.batch_size)

    def sample_data(self):
        # inputs, labels = self.dataset.sample_data(batch_size = self.batch_size)
        return self.dataset.sample_data()
        # if self.mode == 'train':
        #     return inputs, labels
        # elif self.mode == 'eval':
        #     idx = np.arange(self.batch_size)
        #     np.random.shuffle(idx)
        #     idx_supp = np.sort(idx[0 : self.support_size])

        #     ## Evaluating on both support and query data is in-line with NGGP.
        #     x_supp    = inputs[idx_supp]
        #     y_supp    = labels[idx_supp]
        #     x_query   = inputs
        #     y_query   = labels
        #     return x_supp, y_supp, x_query, y_query



class Sine_Dataset():
    def __init__(self, config, batch_size):
        self.AMP = [0.1, 5.0]
        self.PHASE = [0.0, np.pi]
        self.DOMAIN = [-5, 5] if config.in_range else [-5, 10]
        self.NOISE_VAR = 0.1
        self.noise_type = config.sines_noise_type
        self.batch_size = batch_size

    def sample_data(self):
        amplitude = np.random.uniform(self.AMP[0],    self.AMP[1],    size = 1)
        phase =     np.random.uniform(self.PHASE[0],  self.PHASE[1],  size = 1)
        x =         np.random.uniform(self.DOMAIN[0], self.DOMAIN[1], size = self.batch_size)

        # if self.mode == 'eval': x = np.sort(x)

        noises    = np.random.normal(loc = 0.0, scale = self.NOISE_VAR, size = self.batch_size)
        if self.noise_type == "homogeneous":
            y = amplitude * np.sin(x - phase) + noises
        elif self.noise_type == "heterogeneous":
            y = amplitude * np.sin(x + phase) + np.abs(x + phase) * noises

        x = torch.tensor(x, dtype=torch.float).unsqueeze(1)
        y = torch.tensor(y, dtype=torch.float)
        return x, y
    


