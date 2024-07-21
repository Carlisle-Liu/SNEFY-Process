import numpy as np
import torch
import gpytorch

from tqdm import tqdm

# from kernel import snake_kernel, snake
from model.Gaussian_Process import Exact_GP_Model
from model.Backbone import MLP
from model.SquareNet import SquareNet
from data.Dataloader import Sine_Dataset

import matplotlib.pyplot as plt

class ExactSPModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.SquareNet = SquareNet(self.config)
        self.Init_GP_Model(self.config)
        self.Backbone = MLP(self.config) # Backbone and feature extractor are equivalent.

    def Init_GP_Model(self, config):
        self.base_likelihood = gpytorch.likelihoods.GaussianLikelihood()

        train_x = torch.ones(config.train_batch_size, config.data_dim)
        train_y = torch.ones(config.train_batch_size)

        self.Base_GP_Model = Exact_GP_Model(train_x = train_x,
                                            train_y = train_y,
                                            likelihood = self.base_likelihood,
                                            config = config)
        
    def set_mode(self, mode):
        if mode == 'train':
            self.SquareNet.train(), self.Base_GP_Model.train(), self.Backbone.train()
        elif mode == 'eval':
            self.SquareNet.eval(), self.Base_GP_Model.eval(), self.Backbone.eval()
        else:
            raise TypeError("{} mode is not supported in SNEFY Process.".format(mode))
        self.SquareNet.mode = mode

    def mean_prediction(self, GP_pred, feature, num_samples = 10000):
        h = torch.nn.Identity()
        self.SquareNet.set_nu_ddash(nu_dd = GP_pred)
        samples = GP_pred.rsample(torch.Size([num_samples]))
        SP_pred = self.SquareNet(samples.T, feature).reshape((-1, 1)) * h(samples)
        mean = (torch.sum(SP_pred, dim = 0) / num_samples).reshape((-1), )
        return mean

    def train(self, optimiser, config):
        np.random.seed(7)
        torch.manual_seed(7)

        self.set_mode('train')
        sines = Sine_Dataset()
        
        nll_list = list()
        criterion = torch.nn.MSELoss()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.base_likelihood, self.Base_GP_Model)

        pbar = tqdm(range(config.iter_train))
        pbar.set_description("Training")
        for epoch in pbar:
            optimiser.zero_grad()
            ## Sample a batch of training data.
            inputs, labels = sines.sample_data(size = config.train_batch_size, noise = 0.1)

            ## Obtain inputs' latent representations.
            z = self.Backbone(inputs)

            ## Compute GP's posterior predictive distribution.
            self.Base_GP_Model.set_train_data(inputs=z, targets=labels)  
            GP_pred = self.Base_GP_Model(z)

            ## Compute NLL from GP and SP.
            nll_g = - mll(GP_pred, self.Base_GP_Model.train_targets)
            nll_s = - (torch.log(self.SquareNet.tr_K_M_nu(
                z, labels, noise_var = self.SquareNet.noise_var)) - \
                        torch.log(self.SquareNet.tr_K_M_mu())) / z.shape[0]
            loss  = nll_g + nll_s

            loss.backward()
            optimiser.step()
            pbar.set_postfix({'NLL_G': round(nll_g.item(), 3),
                              'NLL_S': round(nll_s.item(), 3),
                              'Noise': round(self.Base_GP_Model.likelihood.noise.item(), 4)})

            if config.plot_train:
                nll_list.append(loss.item())
                if (epoch % 1000) == 0:
                    plt.plot(nll_list)
                    plt.savefig('nll_' + str(epoch).zfill(4) + '.png')
                    plt.close()
            
    def eval(self, config):
        np.random.seed(0)
        torch.manual_seed(0)
        self.set_mode('eval')
        sines = Sine_Dataset(in_range = config.in_range)

        criterion = torch.nn.MSELoss()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.base_likelihood, self.Base_GP_Model)

        mse_list = list()
        nll_list = list()
        pbar = tqdm(range(config.iter_test))
        pbar.set_description("Testing: In-Range")
        for epoch in pbar:
            ## Sample a batch of test data.
            x_all, y_all = sines.sample_data(size = config.test_batch_size, noise = 0.1, sort = True)
            indices = np.arange(config.test_batch_size)
            np.random.shuffle(indices)
            support_indices = np.sort(indices[0 : config.support_size])

            ## Evaluating on both support and query data is in-line with NGGP.
            x_support = x_all[support_indices]
            y_support = y_all[support_indices]
            x_query   = x_all
            y_query   = y_all

            ## Update the GP's support data.
            z_support = self.Backbone(x_support).detach()
            self.Base_GP_Model.train()
            self.Base_GP_Model.set_train_data(inputs=z_support, targets=y_support, strict=False)  
            self.Base_GP_Model.eval()

            ## Obtain inputs' latent representations
            z_query = self.Backbone(x_query).detach()

            # ## Compute GP's posterior predictive distribution.
            GP_pred = self.Base_GP_Model(z_query)

            ## Sampling from SP's predictive distribution and compute the empirical mean prediction.
            SP_pred = self.mean_prediction(GP_pred = GP_pred, feature = z_query)

            ## Compute Mean Squared Error.
            mse = criterion(SP_pred, y_query)
            mse_list.append(mse.item())

            ## Compute NLL from GP and SP.
            nll_g = - mll(self.Base_GP_Model(z_query), y_query)
            nll_s = - (torch.log(self.SquareNet.tr_K_M_nu(z_query, y_query, noise_var = torch.tensor(0.0))) 
                       - torch.log(self.SquareNet.tr_K_M_mu())) / z_query.shape[0]
            nll = nll_g + nll_s
            nll_list.append(nll.item())

        
        if config.in_range:
            print("----------------------------------------------------------------------------")
            print("Average In-Range MSE: " + str(np.mean(mse_list)) + " +- " + str(np.std(mse_list)))
            print("Average In-Range NLL: " + str(np.mean(nll_list)) + " +- " + str(np.std(nll_list)))
            print("----------------------------------------------------------------------------")
        else:
            print("----------------------------------------------------------------------------")
            print("Average Out-of-Range MSE: " + str(np.mean(mse_list)) + " +- " + str(np.std(mse_list)))
            print("Average Out-of-Range NLL: " + str(np.mean(nll_list)) + " +- " + str(np.std(nll_list)))
            print("----------------------------------------------------------------------------")



    def save_checkpoint(self):
        checkpoint            = self.config.save_dir
        gp_state_dict         = self.Base_GP_Model.state_dict()
        likelihood_state_dict = self.base_likelihood.state_dict()
        nn_state_dict         = self.Backbone.state_dict()
        square_dict           = self.SquareNet.state_dict()
        torch.save({'gp': gp_state_dict, 'likelihood': likelihood_state_dict, 
                    'net': nn_state_dict, 'square': square_dict}, checkpoint)
        
    def load_checkpoint(self):
        ckpt = torch.load(self.config.save_dir)
        self.Base_GP_Model.load_state_dict(ckpt['gp'])
        self.base_likelihood.load_state_dict(ckpt['likelihood'])
        self.Backbone.load_state_dict(ckpt['net'])
        self.SquareNet.load_state_dict(ckpt['square'])
