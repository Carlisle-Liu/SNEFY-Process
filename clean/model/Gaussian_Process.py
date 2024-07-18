import gpytorch


class Exact_GP_Model(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, config):
        super(Exact_GP_Model, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        if config.Base_GP_Kernel == 'spectral':
            self.covar_module = gpytorch.kernels.SpectralMixtureKernel(num_mixtures = config.spectral_kernel_mixture_num, 
                                                                       ard_num_dims = config.SN_dim_in)
        elif config.Base_GP_Kernel == 'linear':
            self.covar_module = gpytorch.kernels.LinearKernel()
        elif config.Base_GP_Kernel == 'RBF':
            self.covar_module = gpytorch.kernels.RBFKernel()
        else:
            raise TypeError("{} kernel is not supported".format(config.Base_GP_Kernel))
        
    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)