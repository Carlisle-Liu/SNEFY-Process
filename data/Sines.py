import torch
import numpy as np


class sines_data_loader():
    def __init__(self, config):
        self.dataset = Sine_Dataset(config = config)
        self.mode = config.mode
        self.batch_size = config.train_batch_size if config.mode == 'train' else config.test_batch_size
        self.support_size = config.support_size
        self.noise = config.data_noise


    def sample_data(self):
        inputs, labels = self.dataset.sample_data(size = self.batch_size)
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        if self.mode == 'train':
            return inputs, labels
        elif self.mode == 'eval':
            idx = np.arange(self.batch_size)
            np.random.shuffle(idx)
            idx_supp = np.sort(idx[0 : self.support_size])

            ## Evaluating on both support and query data is in-line with NGGP.
            x_supp    = inputs[idx_supp]
            y_supp    = labels[idx_supp]
            x_query   = inputs
            y_query   = labels
            return x_supp, y_supp, x_query, y_query



class Sine_Dataset():
    def __init__(self, config):
        self.amplitude = [0.1, 5.0]
        self.phase = [0.0, np.pi]
        self.xmin = 0
        self.xmax = 5 if config.in_range else 10
        self.noise = config.data_noise
        self.mode = config.mode

    def sample_data(self, size = 1):
        amplitude = np.random.uniform(self.amplitude[0], self.amplitude[1])
        phase = np.random.uniform(self.phase[0], self.phase[1])

        x = np.random.uniform(self.xmin, self.xmax, size)
        if self.mode == 'eval': x = np.sort(x)

        # sine function
        y = amplitude * np.sin(phase + x)
        if self.noise > 0: y += np.random.normal(loc = 0.0, scale = self.noise, size = y.shape)

        x = torch.tensor(x, dtype=torch.float).unsqueeze(1)
        y = torch.tensor(y, dtype=torch.float)
        return x, y
    


