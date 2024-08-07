import gpytorch

from model.kernel import NN_Kernel


class Exact_GP_Model(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, config):
        super(Exact_GP_Model, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        if config.Base_GP_Kernel == 'spectral':
            self.covar_module = gpytorch.kernels.SpectralMixtureKernel(num_mixtures = config.num_mixture, 
                                                                       ard_num_dims = config.data_dim)
        elif config.Base_GP_Kernel == 'linear':
            self.covar_module = gpytorch.kernels.LinearKernel()
            self.covar_module._set_variance(1.)
            self.covar_module.raw_variance.requires_grad = False
        elif config.Base_GP_Kernel == 'RBF':
            self.covar_module = gpytorch.kernels.RBFKernel()
        elif config.Base_GP_Kernel == 'NN_Linear':
            self.covar_module = NN_Kernel(config = config)
        else:
            raise TypeError("{} kernel is not supported".format(config.Base_GP_Kernel))
        
    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
