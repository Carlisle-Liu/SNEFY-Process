import torch
import numpy as np


class Sine_Data_Loader():
    """Sine function dataset.
    Params:
    -------
    config.noise_type : str
        - choices: [homogeneous, heterogeneous]
    config.batch_size : int
        - depends on config.mode: [train, eval]
    """
    def __init__(self, config):
        # Dataset-specific attributes.
        self.AMP        = [0.1, 5.0]
        self.PHASE      = [0.0, np.pi]
        self.DOMAIN     = [-5, 5] if config.in_range else [-5, 10]
        self.NOISE_VAR  = 0.1

        # Dataset-specific parameters.
        self.noise_type = config.sines_noise_type
        self.batch_size = 10 if config.mode == 'train' else 200

    def sample_data(self):
        """
        Returns
        -------
        x: torch.Tensor
            - size: [10, 1]; 
            - type: torch.float32;
        y: torch.Tensor 
            - size: [10];
            - type: torch.float32;
        """
        # Sample batch-specific amplitude and phase, one for each.
        amplitude = np.random.uniform(self.AMP[0],    self.AMP[1],    size = 1)
        phase     = np.random.uniform(self.PHASE[0],  self.PHASE[1],  size = 1)

        # Sample batch_size number of inputs from the function domain.
        x         = np.random.uniform(self.DOMAIN[0], self.DOMAIN[1], size = self.batch_size)

        # Sample batch_size number additive Gaussian noises.
        noises    = np.random.normal(loc = 0.0, scale = self.NOISE_VAR, size = self.batch_size)

        # Compute the [homogeneous / heteregeneous] noise corrupted labels corresponding to the sampled inputs.
        if self.noise_type == "homogeneous":
            y = amplitude * np.sin(x - phase) + noises
        elif self.noise_type == "heterogeneous":
            y = amplitude * np.sin(x + phase) + np.abs(x + phase) * noises

        x = torch.tensor(x, dtype = torch.float).unsqueeze(1)
        y = torch.tensor(y, dtype = torch.float)

        return x, y
    


