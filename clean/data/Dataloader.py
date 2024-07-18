import torch
import numpy as np




class Sine_Dataset():
    def __init__(self, amplitude = [0.1, 5.0], phase = [0.0, np.pi], in_range = True):
        self.amplitude = amplitude
        self.phase = phase
        self.xmin = 0
        if in_range:
            self.xmax = 5
        else:
            self.xmax = 10

    def sample_data(self, size = 1, noise = 0.0, sort = False):
        amplitude = np.random.uniform(self.amplitude[0], self.amplitude[1])
        phase = np.random.uniform(self.phase[0], self.phase[1])

        x = np.random.uniform(self.xmin, self.xmax, size)
        if sort: x = np.sort(x)

        y = amplitude * np.sin(phase + x)
        if noise > 0: y += np.random.normal(loc = 0.0, scale = noise, size = y.shape)

        x = torch.tensor(x, dtype=torch.float).unsqueeze(1)
        y = torch.tensor(y, dtype=torch.float)
        return x, y