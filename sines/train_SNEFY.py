import numpy as np
import gpytorch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable

import matplotlib.pyplot as plt
import seaborn as sns
sns.set()

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.append('../')
# from methods.SNEFY_sines import SquaredNet
from methods.kernels import snake_kernel
from tqdm import tqdm

import pdb

class Sine_Task():
    """
    A sine wave data distribution object with interfaces designed for MAML.
    """
    def __init__(self, amplitude, phase, xmin, xmax):
        self.amplitude = amplitude
        self.phase = phase
        self.xmin = xmin
        self.xmax = xmax

    def true_function(self, x):
        """
        Compute the true function on the given x.
        """
        return self.amplitude * np.sin(self.phase + x)

    def sample_data(self, size=1, noise=0.0, sort=False):
        """
        Sample data from this task.

        returns:
            x: the feature vector of length size
            y: the target vector of length size
        """
        x = np.random.uniform(self.xmin, self.xmax, size)
        if(sort): x = np.sort(x)
        y = self.true_function(x)
        if(noise>0): y += np.random.normal(loc=0.0, scale=noise, size=y.shape)
        x = torch.tensor(x, dtype=torch.float).unsqueeze(1)
        y = torch.tensor(y, dtype=torch.float)
        return x, y
        
        
class Cosine_Task():
    """
    A sine wave data distribution object with interfaces designed for MAML.
    """
    def __init__(self, amplitude, phase, xmin, xmax):
        self.amplitude = amplitude
        self.phase = phase
        self.xmin = xmin
        self.xmax = xmax

    def true_function(self, x):
        """
        Compute the true function on the given x.
        """
        return self.amplitude * np.cos(self.phase + x)

    def sample_data(self, size=1, noise=0.0, sort=False):
        """
        Sample data from this task.

        returns:
            x: the feature vector of length size
            y: the target vector of length size
        """
        x = np.random.uniform(self.xmin, self.xmax, size)
        if(sort): x = np.sort(x)
        y = self.true_function(x)
        if(noise>0): y += np.random.normal(loc=0.0, scale=noise, size=y.shape)
        x = torch.tensor(x, dtype=torch.float).unsqueeze(1)
        y = torch.tensor(y, dtype=torch.float)
        return x, y

class Task_Distribution():
    """
    The task distribution for sine regression tasks for MAML
    """

    def __init__(self, amplitude_min, amplitude_max, phase_min, phase_max, x_min, x_max, family="sine"):
        self.amplitude_min = amplitude_min
        self.amplitude_max = amplitude_max
        self.phase_min = phase_min
        self.phase_max = phase_max
        self.x_min = x_min
        self.x_max = x_max
        self.family = family

    def sample_task(self):
        """
        Sample from the task distribution.

        returns:
            Sine_Task object
        """
        amplitude = np.random.uniform(self.amplitude_min, self.amplitude_max)
        phase = np.random.uniform(self.phase_min, self.phase_max)
        if(self.family=="sine"):
            return Sine_Task(amplitude, phase, self.x_min, self.x_max)
        elif(self.family=="cosine"):
            return Cosine_Task(amplitude, phase, self.x_min, self.x_max)
        else:
            return None

class Feature(nn.Module):
    def __init__(self, dim):
        super(Feature, self).__init__()
        self.layer1 = nn.Linear(1,  dim)
        self.layer2 = nn.Linear(dim, dim)
        #self.layer3 = nn.Linear(40,1)
        
    def forward(self, x):
        out = F.relu(self.layer1(x))
        # out = F.relu(self.layer2(out))
        out = self.layer2(out)
        #out = self.layer3(out)
        return out

class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        #self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
        #self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=2.5))
        self.covar_module = gpytorch.kernels.SpectralMixtureKernel(num_mixtures=4, ard_num_dims=train_x.shape[1])
        
    def forward(self, x):
        #z = self.feature_extractor(x)
        #z_normalized = z - z.min(0)[0]
        #z_normalized = 2 * (z_normalized / z_normalized.max(0)[0]) - 1
        #x_normalized = x - x.min(0)[0]
        #x_normalized = 2 * (x_normalized / x_normalized.max(0)[0]) - 1
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

def snake(z, a=0.5):
    return z + torch.sin(a*z)**2/a

class SquaredNet(torch.nn.Module):
    """
    Squared neural net with Gaussian base measure
    psi_fun is psi in the squared probability model.
    kernel_fun is K_{\nu'', \psi}, where \nu'' is the Gaussian measure
    """
    def __init__(self, sigma_fun, kernel_fun, n, m, d):
        super().__init__()
        self.sigma_fun = sigma_fun
        self.kernel_fun = kernel_fun
        self.Vmap = torch.nn.Linear(n, m, bias=False)
        torch.nn.init.normal_(self.Vmap.weight, 0, np.sqrt(1.0/n))
        self.Wmap = torch.nn.Linear(d, n, bias=True)
        torch.nn.init.normal_(self.Wmap.weight, 0, 1.)
        self.Wmap.bias = torch.nn.Parameter(torch.ones_like(self.Wmap.bias))

    def set_nu_ddash(self, nu_dd):
        self.nu_ddash = nu_dd
        self.mean = self.nu_ddash.mean
        self.covar_mat = self.nu_ddash.covariance_matrix
    
    def _forward_numerator(self, f, gamma_star):
        gamma_inv_f = torch.linalg.lstsq(gamma_star, f).solution
        net_out = self.Vmap(self.sigma_fun(self.Wmap(gamma_inv_f.T)))

        return torch.linalg.norm(net_out, dim=1)**2

    def _forward_denominator(self, gamma_star):
        M = self.Vmap.weight.T @ self.Vmap.weight
        W_gamma_inv = self.Wmap.weight @ torch.linalg.pinv(gamma_star)
        # Cholesky fails, but eigendecomp works (some eigenvalues are
        # numerically negative)
        # WA = W_gamma_inv @ torch.linalg.cholesky(self.covar_mat) + 1e-6 * torch.eye(self.covar_mat.shape[0])
        eig = torch.linalg.eigh(self.covar_mat)
        fac = eig[1] @ torch.sqrt(torch.diag(torch.clip(eig[0], 0, None)))

        #WA = self.Wmap.weight @ torch.linalg.lstsq(gamma_star, fac).solution
        WA = W_gamma_inv @ fac
        Wmpb = self.Wmap.bias + W_gamma_inv @ self.mean
        K = self.kernel_fun(WA, WA, Wmpb[:, None], Wmpb[:, None])

        return torch.sum(M * K)

    def forward(self, f, gamma_star):
        num = self._forward_numerator(f, gamma_star)
        denom = self._forward_denominator(gamma_star)

        # pdb.set_trace()

        return num / denom

        
    def forward_marginal(self, f, gamma_star, marginal_dim=0):
        M = self.Vmap.weight.T @ self.Vmap.weight
        W_gamma_inv = self.Wmap.weight @ torch.linalg.pinv(gamma_star)

        # Keep the column corresponding to the marginal distribution aside
        W_gamma_inv_marg = W_gamma_inv[:, marginal_dim]
        W_gamma_inv = torch.hstack((W_gamma_inv[:, :marginal_dim], W_gamma_inv[:, marginal_dim+1:]))

        covar_mat = torch.hstack((self.covar_mat[:, :marginal_dim], self.covar_mat[:, marginal_dim+1:]))
        covar_mat = torch.vstack((covar_mat[:marginal_dim, :], covar_mat[marginal_dim+1:, :]))
        mean = torch.cat((self.mean[:marginal_dim], self.mean[marginal_dim + 1:]))

        # Cholesky fails, but eigendecomp works (some eigenvalues are
        # numerically negative)
        # eig = torch.linalg.eigh(covar_mat)
        # fac = eig[1] @ torch.sqrt(torch.diag(torch.clip(eig[0], 0, None)))

        WA = W_gamma_inv @ torch.linalg.cholesky(covar_mat + 1e-6 * torch.eye(covar_mat.shape[0]))
        # WA = W_gamma_inv @ fac

        # Remmber to add the marginal back in to the bias
        Wmpb = self.Wmap.bias + W_gamma_inv @ mean + W_gamma_inv_marg * f[marginal_dim]
        
        K = self.kernel_fun(WA, WA, Wmpb[:,None], Wmpb[:,None])

        return torch.sum(K * M) / self._forward_denominator(gamma_star)

    def tr_K_M_mu(self):
        M = self.Vmap.weight.T @ self.Vmap.weight
        W = self.Wmap.weight
        b = self.Wmap.bias

        K = self.kernel_fun(W, W, b[:,None], b[:,None])
        return torch.sum(M * K)

    def tr_K_M_nu(self, gamma_X, Y, noise_var):
        temp = torch.eye(gamma_X.shape[0])
        temp1 = torch.eye(gamma_X.shape[1])

        mean = gamma_X.T @ torch.linalg.solve(gamma_X @ gamma_X.T + noise_var * temp, Y)
        covar = temp1 - gamma_X.T @ torch.linalg.solve(gamma_X @ gamma_X.T + noise_var * temp, gamma_X)

        M = self.Vmap.weight.T @ self.Vmap.weight
        W = self.Wmap.weight 
        b = self.Wmap.bias

        # covar = covar + 1e-6
        decomp = torch.linalg.cholesky(covar)
        WA = W @ decomp
        bias = b + W @ mean

        K = self.kernel_fun(WA, WA, bias[:, None], bias[:, None])
        return torch.sum(M * K)
    
    def tr_K_M_nu_test(self, gamma_X, Y, noise_var):
        temp = torch.eye(gamma_X.shape[0])
        temp1 = torch.eye(gamma_X.shape[1])

        mean = gamma_X.T @ torch.linalg.solve(gamma_X @ gamma_X.T + noise_var * temp, Y)
        covar = temp1 - gamma_X.T @ torch.linalg.solve(gamma_X @ gamma_X.T + noise_var * temp, gamma_X)

        M = self.Vmap.weight.T @ self.Vmap.weight
        W = self.Wmap.weight 
        b = self.Wmap.bias

        eig = torch.linalg.eigh(covar)
        fac = eig[1] @ torch.sqrt(torch.diag(torch.clip(eig[0], 0, None)))
        WA = W @ fac
        bias = b + W @ mean

        K = self.kernel_fun(WA, WA, bias[:, None], bias[:, None])
        return torch.sum(M * K)


def save_checkpoint(likelihood, gp, net, SNet, checkpoint='SP'):
    # save state
    gp_state_dict         = gp.state_dict()
    likelihood_state_dict = likelihood.state_dict()
    nn_state_dict         = net.state_dict()
    square_dict           = SNet.state_dict()
    torch.save({'gp': gp_state_dict, 'likelihood': likelihood_state_dict, 
                'net': nn_state_dict, 'square': square_dict}, checkpoint)

def load_checkpoint(likelihood, gp, net, SNet, checkpoint='SP'):
    ckpt = torch.load(checkpoint)
    gp.load_state_dict(ckpt['gp'])
    likelihood.load_state_dict(ckpt['likelihood'])
    net.load_state_dict(ckpt['net'])
    SNet.load_state_dict(ckpt['square'])


def main():
    ## Define SquaredNet related parameters.
    DIM_FEATURE    = 5
    DIM_LATENT     = 2
    NOISE_VAR      = 0.1 # Overfits train data if too small. # If this can be 0, then NLL results can be better.
    VERSION        = 3
    # Manually select a model name for test
    MODEL_NAME     = './model_weights/SP_Model_DIM_{}_{}_V{}'.format(DIM_FEATURE, 
                                                                     DIM_LATENT, 
                                                                     VERSION)
    # MODEL_NAME     = './model_weights/SP_the_very_best'
    
    ## Define training parameters.
    TRAIN_MODEL    = False # Whether to train a new model.
    TRAIN_SEED     = 7
    np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    TRAIN_ITER     = 50000
    N_SHOT_TRAIN   = 10
    N_SHOT_TEST    = 5
    TRAIN_RANGE    = (-5.0, 5.0)
    TEST_RANGE_IN  = (-5.0, 5.0)
    TEST_RANGE_OUT = (-5.0, 10.0)
    data_train     = Task_Distribution(amplitude_min=0.1, amplitude_max=5.0, phase_min=0.0, phase_max=np.pi, 
                                       x_min=TRAIN_RANGE[0], x_max=TRAIN_RANGE[1], family="sine")
    
    ## Initialise networks, kernels and optimiser.
    net            = Feature(dim=DIM_FEATURE)
    likelihood     = gpytorch.likelihoods.GaussianLikelihood()
    dummy_inputs   = torch.zeros([N_SHOT_TRAIN, DIM_FEATURE])
    dummy_labels   = torch.zeros([N_SHOT_TRAIN])
    gp             = ExactGPModel(dummy_inputs, dummy_labels, likelihood) # Default kernel is RBF.
    SNet           = SquaredNet(sigma_fun=snake, kernel_fun=snake_kernel, n=DIM_LATENT, m=1, d=DIM_FEATURE)
    optimizer      = torch.optim.Adam([{'params': gp.parameters(), 'lr': 1e-3},
                                    {'params': net.parameters(), 'lr': 1e-3},
                                    {'params': SNet.parameters(), 'lr': 1e-2}])
    
    ## Set up loss function and evaluation metrics.
    mll            = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, gp)
    criterion      = nn.MSELoss()

    ## Define testing parameters.
    TEST_SEED      = 0 # The default seed of 0 (same as DKT and NGGP) happens to produce the best result.
    TEST_ITER      = 10
    data_test_in   = Task_Distribution(amplitude_min=0.1, amplitude_max=5.0, phase_min=0.0, phase_max=np.pi, 
                                       x_min=TEST_RANGE_IN[0], x_max=TEST_RANGE_IN[1], family="sine")
    data_test_out  = Task_Distribution(amplitude_min=0.1, amplitude_max=5.0, phase_min=0.0, phase_max=np.pi, 
                                       x_min=TEST_RANGE_OUT[0], x_max=TEST_RANGE_OUT[1], family="sine")

    if TRAIN_MODEL:
        ## Training
        likelihood.train(), gp.train(), net.train(), SNet.train()
        pbar = tqdm(range(TRAIN_ITER))
        pbar.set_description("Training")
        for epoch in pbar:
            optimizer.zero_grad()
            ## Sample a batch of training data.
            inputs, labels = data_train.sample_task().sample_data(N_SHOT_TRAIN, noise=0.1)

            ## Obtain inputs' latent representations.
            z = net(inputs)

            ## Compute GP's predictive distribution.
            gp.set_train_data(inputs=z, targets=labels)  
            predictions = gp(z)

            ## Compute NLL from GP and SP.
            nll_g = - mll(predictions, gp.train_targets)
            nll_s = - (torch.log(SNet.tr_K_M_nu(z, labels, noise_var=NOISE_VAR)) 
                    - torch.log(SNet.tr_K_M_mu())) / z.shape[0]
            loss  = nll_g + nll_s

            loss.backward()
            optimizer.step()
            mse = criterion(predictions.mean, labels)
            pbar.set_postfix({'MSE': round(mse.item(), 3),
                            'Loss_G': round(nll_g.item(), 3),
                            'Loss_S': round(nll_s.item(), 3),
                            'Noise': round(gp.likelihood.noise.item(), 3)})

        ## Save Checkpoint
        save_checkpoint(likelihood=likelihood, gp=gp, net=net, SNet=SNet, checkpoint=MODEL_NAME)


    ## Load CheckPoint
    load_checkpoint(likelihood=likelihood, gp=gp, net=net, SNet=SNet, checkpoint=MODEL_NAME)

    ## Testing In-Range
    gp.eval(), likelihood.eval(), net.eval(), SNet.eval()
    mse_list = list()
    nll_list = list()
    pbar = tqdm(range(TEST_ITER))
    np.random.seed(TEST_SEED)
    torch.manual_seed(TEST_SEED)
    pbar.set_description("Testing: In-Range")
    for epoch in pbar:
        ## Sample a batch of test data.
        sample_task = data_test_in.sample_task()
        sample_size = 200
        x_all, y_all = sample_task.sample_data(sample_size, noise=0.1, sort=True)
        indices = np.arange(sample_size)
        np.random.shuffle(indices)
        support_indices = np.sort(indices[0 : N_SHOT_TEST])

        ## Evaluating on both support and query data is in-line with NGGP.
        x_support = x_all[support_indices]
        y_support = y_all[support_indices]
        x_query   = x_all
        y_query   = y_all

        ## Update the GP's support data.
        z_support = net(x_support).detach()
        gp.train()
        gp.set_train_data(inputs=z_support, targets=y_support, strict=False)  
        gp.eval()

        ## Obtain inputs' latent representations
        z_query = net(x_query).detach()

        # ## Compute GP's predictive distribution.
        num_samples = 1000
        gp_pred     = gp(z_query)

        ## Sampling from SP's predictive distribution and compute the empirical mean prediction.
        h = torch.nn.Identity()
        SNet.set_nu_ddash(nu_dd = gp_pred)
        samples     = gp_pred.rsample(torch.Size([num_samples]))
        SP_pred     = SNet(samples.T, z_query).reshape((-1, 1)) * h(samples)
        mean        = (torch.sum(SP_pred, dim = 0) / num_samples).reshape((-1), )

        ## Compute Mean Squared Error.
        mse = criterion(mean, y_query)
        mse_list.append(mse.item())

        ## Compute NLL from GP and SP.
        nll_g = - mll(likelihood(gp(z_query)), y_query)
        nll_s = - (torch.log(SNet.tr_K_M_nu_test(z_query, y_query, noise_var=NOISE_VAR)) 
                   - torch.log(SNet.tr_K_M_mu())) / z_query.shape[0]
        nll = nll_g + nll_s
        nll_list.append(nll.item())
    
    print("----------------------------------------------------------------------------")
    print("Average In-Range MSE: " + str(np.mean(mse_list)) + " +- " + str(np.std(mse_list)))
    print("Average In-Range NLL: " + str(np.mean(nll_list)) + " +- " + str(np.std(nll_list)))
    print("----------------------------------------------------------------------------")


    ## Testing Out-of-Range
    gp.eval(), likelihood.eval(), net.eval(), SNet.eval()
    mse_list = list()
    nll_list = list()
    pbar = tqdm(range(TEST_ITER))
    np.random.seed(TEST_SEED)
    torch.manual_seed(TEST_SEED)
    pbar.set_description("Testing: In-Range")
    for epoch in pbar:
        ## Sample a batch of test data.
        sample_task = data_test_out.sample_task()
        sample_size = 200
        x_all, y_all = sample_task.sample_data(sample_size, noise=0.1, sort=True)
        indices = np.arange(sample_size)
        np.random.shuffle(indices)
        support_indices = np.sort(indices[0 : N_SHOT_TEST])

        ## Evaluating on both support and query data is in-line with NGGP.
        x_support = x_all[support_indices]
        y_support = y_all[support_indices]
        x_query   = x_all
        y_query   = y_all

        ## Update the GP's support data.
        z_support = net(x_support).detach()
        gp.train()
        gp.set_train_data(inputs=z_support, targets=y_support, strict=False)  
        gp.eval()

        ## Obtain inputs' latent representations
        z_query = net(x_query).detach()

        # ## Compute GP's predictive distribution.
        num_samples = 1000
        gp_pred     = gp(z_query)

        ## Sampling from SP's predictive distribution and compute the empirical mean prediction.
        h = torch.nn.Identity()
        SNet.set_nu_ddash(nu_dd = gp_pred)
        samples     = gp_pred.rsample(torch.Size([num_samples]))
        SP_pred     = SNet(samples.T, z_query).reshape((-1, 1)) * h(samples)
        mean        = (torch.sum(SP_pred, dim = 0) / num_samples).reshape((-1), )

        ## Compute Mean Squared Error.
        mse = criterion(mean, y_query)
        mse_list.append(mse.item())

        ## Compute NLL from GP and SP.
        nll_g = - mll(likelihood(gp(z_query)), y_query)
        nll_s = - (torch.log(SNet.tr_K_M_nu_test(z_query, y_query, noise_var=NOISE_VAR)) 
                   - torch.log(SNet.tr_K_M_mu())) / z_query.shape[0]
        nll = nll_g + nll_s
        nll_list.append(nll.item())
    
    print("----------------------------------------------------------------------------")
    print("Average Out-of-Range MSE: " + str(np.mean(mse_list)) + " +- " + str(np.std(mse_list)))
    print("Average Out-of-Range NLL: " + str(np.mean(nll_list)) + " +- " + str(np.std(nll_list)))
    print("----------------------------------------------------------------------------")

if __name__ == "__main__":
    main()
