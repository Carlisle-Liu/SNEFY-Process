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


class SinusoidalDataGenerator(object):
    """
    Data Generator capable of generating batches of sinusoid data.
    A "class" is considered a particular sinusoid function.
    """

    def __init__(self, num_samples_per_class, batch_size=5, output_dim=1, multidimensional_amp=False,
                 multidimensional_phase=False, noise='hetero_multi', out_of_range=False):
        """
        Args:
            num_samples_per_class: num samples to generate per class in one batch
            batch_size: size of meta batch size (e.g. number of functions)
        """
        self.batch_size = batch_size
        self.num_samples_per_class = num_samples_per_class
        self.num_classes = 1  # by default 1 (only relevant for classification problems)

        self.generate = self.generate_sinusoid_batch
        self.amp_range = [0.1, 5.0]
        self.phase_range = [0, np.pi]
        self.input_range = [-5.0, 5.0]
        if out_of_range:
            self.input_range = [-5.0, 10.0]
        self.dim_input = 1
        self.dim_output = output_dim
        self.multidimensional_amp = multidimensional_amp
        self.multidimensional_phase = multidimensional_phase
        self.noise = noise

    def generate_sinusoid_batch(self, input_idx=None):
        # input_idx is used during qualitative testing --the number of examples used for the grad update



        if self.multidimensional_amp:
            # y_1 = A_1*sinus(x_1+phi)
            # y_2 = A_2*sinus(x_2+phi)
            # ...
            amp = np.random.uniform(self.amp_range[0], self.amp_range[1], [self.batch_size, self.dim_output])
        else:
            # y_1 = A*sinus(x_1+phi)
            # y_2 = A*sinus(x_2+phi)
            # ...
            amp = np.random.uniform(self.amp_range[0], self.amp_range[1], [self.batch_size])

        if self.multidimensional_phase:
            # y_1 = A*sinus(x_1+phi_1)
            # y_2 = A*sinus(x_2+phi_2)
            # ...
            phase = np.random.uniform(self.phase_range[0], self.phase_range[1], [self.batch_size, self.dim_output])
        else:
            # y_1 = A*sinus(x_1+phi)
            # y_2 = A*sinus(x_2+phi)
            # ...
            phase = np.random.uniform(self.phase_range[0], self.phase_range[1], [self.batch_size])

        if self.noise == "gaussian" or self.noise =="hetero_multi":
            noise = np.random.normal(0, 0.1, [self.batch_size, self.num_samples_per_class, self.dim_output])
        elif self.noise == "heterogeneous":

          
            noise = [np.random.uniform(-0.1,0.1, [self.batch_size, self.num_samples_per_class, self.dim_output]),
                          np.random.normal(0, 0.75, [self.batch_size, self.num_samples_per_class, self.dim_output]),
                          np.random.uniform(-0.2, 0.2, [self.batch_size, self.num_samples_per_class, self.dim_output]),
                          np.random.normal(0, 0.75, [self.batch_size, self.num_samples_per_class, self.dim_output]),
                          np.random.uniform(-0.2, 0.2, [self.batch_size, self.num_samples_per_class, self.dim_output]),
                          np.random.uniform(-0.1, 0.1, [self.batch_size, self.num_samples_per_class, self.dim_output]),
                          np.random.normal(0, 0.75, [self.batch_size, self.num_samples_per_class, self.dim_output]),
                          np.random.uniform(-0.1, 0.1, [self.batch_size, self.num_samples_per_class, self.dim_output])]
        elif self.noise == "exp":
            noise = np.random.exponential(0.5, size=[self.batch_size, self.num_samples_per_class, self.dim_output])
        else:
            noise = np.zeros([self.batch_size, self.num_samples_per_class, self.dim_output])

        outputs = np.zeros([self.batch_size, self.num_samples_per_class, self.dim_output])
        init_inputs = np.zeros([self.batch_size, self.num_samples_per_class, self.dim_input])
        for func in range(self.batch_size):
            if self.noise == "heterpgeneous":
                numbers = np.random.rand(7) * 10 - 5
                sorted = np.sort(numbers)
                self.split_intervals = [(-5.0, sorted[0])]
                for i in range(1, len(sorted)):
                    self.split_intervals += [(sorted[i-1], sorted[i])]
                self.split_intervals += [(sorted[-1], 5.0)]

            init_inputs[func] = np.random.uniform(self.input_range[0], self.input_range[1],
                                                  [self.num_samples_per_class, self.dim_input])
            if input_idx is not None:
                init_inputs[:, input_idx:, 0] = np.linspace(self.input_range[0], self.input_range[1],
                                                            num=self.num_samples_per_class - input_idx, retstep=False)


            outputs[func] = amp[func] * np.sin(init_inputs[func] - phase[func])
            if self.noise == "heterogeneous":
                for i, s in enumerate(self.split_intervals):
                    mask = (init_inputs[func]>=s[0]) & (init_inputs[func]<s[1])
                    outputs[func][mask]=outputs[func][mask]+noise[i][func][mask]
            elif self.noise == "hetero_multi":
                outputs[func] = amp[func] * np.sin(init_inputs[func] + phase[func]) + abs(
                    (init_inputs[func] + phase[func])) * noise[func]
            elif self.noise == "exp":
                outputs[func] = amp[func] * np.sin(init_inputs[func] + phase[func]) + noise[func]
            else:
                outputs[func] = outputs[func] + noise[func]
        return init_inputs.astype(np.float32), outputs.astype(np.float32), amp.astype(np.float32), phase.astype(
            np.float32)
    

def get_support_query_sines(Sine_Dataset, n_support):
    batch, batch_labels, _, _ = Sine_Dataset.generate()

    inputs = torch.from_numpy(batch)
    targets = torch.from_numpy(batch_labels).view(batch_labels.shape[0], -1)

    support_ind = list(np.random.choice(list(range(200)), replace=False, size=n_support))
    query_ind = [i for i in range(200) if i not in support_ind]

    x_all = inputs
    y_all = targets
    x_support = inputs[:, support_ind, :]
    y_support = targets[:, support_ind]
    return x_all, x_support, y_all, y_support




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
        #self.feature_extractor = feature_extractor
        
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

        WA = W_gamma_inv @ torch.linalg.cholesky(covar_mat + 1e-6*torch.eye(covar_mat.shape[0]))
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

        # # Cholesky fails, but eigendecomp works
        # #WA = W @ torch.linalg.cholesky(covar)
        # eig = torch.linalg.eigh(covar)

        # eig_val = eig[0].cuda()
        # eig_vec = eig[1].cuda()

        ## Verify with a small positive number in the clip.
        # fac = eig_vec @ torch.sqrt(torch.diag(torch.clip(eig_val, 0, None)))
        # eig = torch.linalg.eigh(covar)
        # fac = eig[1] @ torch.sqrt(torch.diag(torch.clip(eig[0], 0, None)))
        # WA = W @ fac
        # Hack the Cholesky with a slight diagonal term.
        covar = covar + 1e-6
        decomp = torch.linalg.cholesky(covar)
        WA = W @ decomp
        bias = b + W @ mean

        K = self.kernel_fun(WA, WA, bias[:,None], bias[:,None])
        return torch.sum(M * K)
    
    def tr_K_M_nu_test(self, gamma_X, Y, noise_var):
        temp = torch.eye(gamma_X.shape[0])
        temp1 = torch.eye(gamma_X.shape[1])

        mean = gamma_X.T @ torch.linalg.solve(gamma_X @ gamma_X.T + noise_var * temp, Y)
        covar = temp1 - gamma_X.T @ torch.linalg.solve(gamma_X @ gamma_X.T + noise_var * temp, gamma_X)

        M = self.Vmap.weight.T @ self.Vmap.weight
        W = self.Wmap.weight 
        b = self.Wmap.bias

        ## Verify with a small positive number in the clip.
        # fac = eig_vec @ torch.sqrt(torch.diag(torch.clip(eig_val, 0, None)))
        eig = torch.linalg.eigh(covar)
        fac = eig[1] @ torch.sqrt(torch.diag(torch.clip(eig[0], 0, None)))
        WA = W @ fac
        # Hack the Cholesky with a slight diagonal term.
        # covar = covar + 1e-6
        # decomp = torch.linalg.cholesky(covar)
        # WA = W @ decomp
        bias = b + W @ mean

        K = self.kernel_fun(WA, WA, bias[:,None], bias[:,None])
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
    ## Set seed
    r_seed = 7
    np.random.seed(r_seed)
    torch.manual_seed(r_seed)

    DIM_FEATURE = 5
    DIM_LATENT = 2


    ## Defining model
    n_shot_train = 10
    n_shot_test = 5
    train_range=(-5.0, 5.0)
    test_range=(-5.0, 10.0) # This must be (-5, +10) for the out-of-range condition
    criterion = nn.MSELoss()
    # tasks     = Task_Distribution(amplitude_min=0.1, amplitude_max=5.0, 
    #                               phase_min=0.0, phase_max=np.pi, 
    #                               x_min=train_range[0], x_max=train_range[1], 
    #                               family="sine")
    net       = Feature(dim=DIM_FEATURE)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    dummy_inputs = torch.zeros([n_shot_train, DIM_FEATURE])
    dummy_labels = torch.zeros([n_shot_train])
    gp = ExactGPModel(dummy_inputs, dummy_labels, likelihood)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, gp)
    ACT = snake
    SNet = SquaredNet(sigma_fun=ACT, kernel_fun=snake_kernel, n=DIM_LATENT, m=1, d=DIM_FEATURE)

    optimizer = torch.optim.Adam([{'params': gp.parameters(), 'lr': 1e-3},
                                  {'params': net.parameters(), 'lr': 1e-3},
                                  {'params': SNet.parameters(), 'lr': 2e-2}])

    ## Training
    likelihood.train()
    gp.train()
    net.train()
    SNet.train()

    # likelihood, gp, net, SNet = likelihood.cuda(), gp.cuda(), net.cuda(), SNet.cuda()

    tot_iterations = 10000 #50000
    pbar = tqdm(range(tot_iterations))
    # for epoch in range(tot_iterations):
    for epoch in pbar:
        optimizer.zero_grad()
        
        batch, batch_labels, _, _ = SinusoidalDataGenerator(num_samples_per_class=n_shot_train).generate()
        batch = torch.from_numpy(batch)
        batch_labels = torch.from_numpy(batch_labels).view(batch_labels.shape[0], -1)

        dataloader = zip(batch, batch_labels)

        for _, (inputs, labels) in enumerate(dataloader):

            z = net(inputs)
            gp.set_train_data(inputs=z, targets=labels)  
            predictions = gp(z)
            nll_g = - mll(predictions, gp.train_targets)
            nll_s = - (torch.log(SNet.tr_K_M_nu(z, labels, noise_var=0.1)) - torch.log(SNet.tr_K_M_mu())) / z.shape[0]


            loss = nll_g + nll_s
            loss.backward()
            optimizer.step()
            mse = criterion(predictions.mean, labels)
            pbar.set_postfix({'MSE': round(mse.item(), 3),
                            'Loss': round(loss.item(), 3),
                            'Loss_G': round(nll_g.item(), 3),
                            'Loss_S': round(nll_s.item(), 3),
                            'Noise': round(gp.likelihood.noise.item(), 3)})

    save_checkpoint(likelihood=likelihood, gp=gp, net=net, SNet=SNet, checkpoint='SP_Hetero_Seed_{}'.format(r_seed))
    

    load_checkpoint(likelihood=likelihood, gp=gp, net=net, SNet=SNet, checkpoint='SP_Hetero_Seed_{}'.format(r_seed))

    ## Test phase on a new sine/cosine wave
    # tasks_test = Task_Distribution(amplitude_min=0.1, amplitude_max=5.0, 
    #                                phase_min=0.0, phase_max=np.pi, 
    #                                x_min=test_range[0], x_max=test_range[1], 
    #                                family="sine")
    # print("Test, please wait...")



    likelihood.eval()    
    net.eval()
    SNet.eval()
    tot_iterations=10
    mse_list = list()
    nll_list = list()
    pbar_test = tqdm(range(tot_iterations))
    for seed in range(1):
        np.random.seed(seed)
        torch.manual_seed(seed)
        for epoch in pbar_test:
            # sample_task = tasks_test.sample_task()
            # sample_size = 200
            # x_all, y_all = sample_task.sample_data(sample_size, noise=0.1, sort=True)

            input_all, input_support, label_all, label_support = get_support_query_sines(Sine_Dataset=SinusoidalDataGenerator(num_samples_per_class=200, out_of_range=False), 
                                                                         n_support=n_shot_test)
            n = np.random.randint(0, input_support.shape[0])
            x_query, x_support, y_query, y_support = input_all[n], input_support[n], label_all[n], label_support[n]

            # # x_all, y_all = x_all.cuda(), y_all.cuda()
            # indices = np.arange(sample_size)
            # np.random.shuffle(indices)
            # support_indices = np.sort(indices[0 : n_shot_test])

            # query_indices = np.sort(indices[n_shot_test:])
            # x_support = x_all[support_indices]
            # y_support = y_all[support_indices]
            # # x_query = x_all[query_indices]
            # # y_query = y_all[query_indices]

            # x_query = x_all
            # y_query = y_all

            #Feed the support set
            z_support = net(x_support).detach()
            gp.train()
            gp.set_train_data(inputs=z_support, targets=y_support, strict=False)  
            gp.eval()

            #Evaluation on query set
            z_query = net(x_query).detach()
            # mean = likelihood(gp(z_query)).mean

            # SP mean prediction through random sampling
            h = torch.nn.Identity()
            num_samples = 100
            gp_pred = gp(z_query)
            samples = gp_pred.rsample(torch.Size([num_samples]))
            SNet.set_nu_ddash(nu_dd = gp_pred)
            SP_pred = SNet(samples.T, z_query).reshape((-1, 1)) * h(samples)
            mean = (torch.sum(SP_pred, dim = 0) / num_samples).reshape((-1), )

            # pdb.set_trace()

            mse = criterion(mean, y_query)
            mse_list.append(mse.item())

            nll_g = - mll(likelihood(gp(z_query)), y_query)
            nll_s = - (torch.log(SNet.tr_K_M_nu_test(z_query, y_query, noise_var=0.0)) - torch.log(SNet.tr_K_M_mu())) / z_query.shape[0]
            nll = nll_g + nll_s
            nll_list.append(nll.item())

            pbar_test.set_postfix({'MSE': mse.item(),
                                'NLL': nll.item(),
                                'NLL_G': nll_g.item(),
                                'NLL_S': nll_s.item()})
        

        # print("-------------------")
        print("Average MSE: " + str(np.mean(mse_list)) + " +- " + str(np.std(mse_list)))
        # print("-------------------")

        # print("-------------------")
        print("Average NLL: " + str(np.mean(nll_list)) + " +- " + str(np.std(nll_list)))
        print("-------------------")


if __name__ == "__main__":
    main()
