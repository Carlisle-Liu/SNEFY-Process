import numpy as np
import torch
import gpytorch
import os
import pdb

# from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt

from model.Gaussian_Process import Exact_GP_Model
from model.Backbone import MLP
from model.SquareNet import SquareNet
from data.Sines import sines_data_loader
from data.Dataloader import Data_Iterator
from utility.utility import setup_seed, squared_error


class ExactSPModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.SquareNet = SquareNet(self.config)
        self.Init_GP_Model(self.config)
        self.Backbone = MLP(self.config) # Backbone and feature extractor are equivalent.
        self.init_ckpt_dir()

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

    def init_ckpt_dir(self):
        ckpt_dir = os.path.join("./experiment", self.config.dataset_name, self.config.exp_name)

        dataset_subdir = os.path.join("./experiment", self.config.dataset_name)
        if not os.path.exists(dataset_subdir):
            os.makedirs(dataset_subdir)

        while os.path.exists(ckpt_dir) and self.config.mode == 'train':
            decision = str(input("Checkpoint already exists. Type [OW] to overwrite, or [NEW_EXP_NAME] to rename.\n"))
            if decision == 'OW':
                break
            else:
                ckpt_dir = os.path.join("./experiment", self.config.dataset_name, decision)
        self.ckpt_dir = ckpt_dir

    # def mean_prediction(self, GP_pred, feature, num_samples = 10000):
    #     h = torch.nn.Identity()
    #     self.SquareNet.set_nu_ddash(nu_dd = GP_pred)
    #     samples = GP_pred.rsample(torch.Size([num_samples]))
    #     SP_pred = self.SquareNet(samples.T, feature).reshape((-1, 1)) * h(samples)
    #     mean = (torch.sum(SP_pred, dim = 0) / num_samples).reshape((-1), )
    #     return mean
    
    def mean_prediction(self, GP_pred, feature, num_samples = 10000, h = None, hargs = []):
        self.SquareNet.set_nu_ddash(nu_dd = GP_pred)
        samples = GP_pred.rsample(torch.Size([num_samples]))

        if h is None:
            h_eval = samples
        else:
            h_eval = h(samples, hargs)

        SP_pred = self.SquareNet(samples.T, feature).reshape((-1, 1)) * h_eval
        mean = (torch.sum(SP_pred, dim = 0) / num_samples).reshape((-1), )
        return mean

    def train(self, optimiser, config):
        setup_seed(config.train_seed)
        self.set_mode('train')
        D_Loader = Data_Iterator(config = config)
        
        nll_list = list()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.base_likelihood, self.Base_GP_Model)

        pbar = tqdm(range(config.iter_train))
        pbar.set_description("Training")
        for epoch in pbar:
            optimiser.zero_grad()
            ## Sample a batch of training data.
            inputs, labels = D_Loader.sample_data()

            ## Obtain inputs' latent representations.
            z = self.Backbone(inputs)

            ## Compute GP's posterior predictive distribution.
            self.Base_GP_Model.set_train_data(inputs=z, targets=labels)  
            GP_pred = self.Base_GP_Model(z)

            ## Compute NLL from GP and SP.
            nll_g = - mll(GP_pred, self.Base_GP_Model.train_targets)
            nll_s = self.SquareNet.compute_NLL(feature = z, label = labels)
            loss  = nll_g + nll_s

            loss.backward()
            optimiser.step()
            pbar.set_postfix({'NLL_G': round(nll_g.item(), 3),
                              'NLL_S': round(nll_s.item(), 3),
                              'Noise': round(self.Base_GP_Model.likelihood.noise.item(), 3)})

            if config.plot_train:
                nll_list.append(loss.item())
                if (epoch % 1000) == 0:
                    plt.plot(nll_list)
                    plt.savefig('nll_' + str(epoch).zfill(4) + '.png')
                    plt.close()

        self.save_checkpoint()
            
    def eval(self, config):
        setup_seed(config.test_seed)
        self.load_checkpoint()
        self.set_mode('eval')
        # sines = sines_data_loader(config = config)
        D_Loader = Data_Iterator(config = config)

        criterion = torch.nn.MSELoss()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.base_likelihood, self.Base_GP_Model)

        mse_list_0 = list()
        mse_list_1 = list()
        mse_list_2 = list()
        nll_list = list()
        pbar = tqdm(range(config.iter_test))
        pbar.set_description("Testing: In-Range")
        for epoch in pbar:
            x_support, y_support, x_query, y_query = D_Loader.sample_data()

            ## Update the GP's support data.
            z_support = self.Backbone(x_support).detach()
            self.Base_GP_Model.train()
            self.Base_GP_Model.set_train_data(inputs=z_support, targets=y_support, strict=False)  
            self.Base_GP_Model.eval()

            ## Obtain inputs' latent representations
            z_query = self.Backbone(x_query).detach()

            # ## Compute GP's posterior predictive distribution.
            GP_pred = self.Base_GP_Model(z_query)

            # ## Sampling from SP's predictive distribution and compute the empirical mean prediction.
            # SP_pred = self.mean_prediction(GP_pred = GP_pred, feature = z_query)

            ## Compute Mean Squared Error.
            mse_list_2.append(criterion(self.mean_prediction(GP_pred = GP_pred, 
                                                             feature = z_query), 
                                                             y_query).item())
            
            mse_list_1.append(torch.mean(self.mean_prediction(GP_pred = GP_pred, 
                                                              feature = z_query,
                                                              h = squared_error, 
                                                              hargs = y_query)).item())

            mse_list_0.append(criterion(GP_pred.mean, y_query).item())

            ## Compute NLL from GP and SP.
            nll_g = - mll(self.Base_GP_Model(z_query), y_query)
            nll_s = self.SquareNet.compute_NLL(feature = z_query, label = y_query)
            nll = nll_g + nll_s
            nll_list.append(nll.item())

        
        if config.in_range:
            print("----------------------------------------------------------------------------")
            print("Average In-Range MSE (GP): " + str(np.mean(mse_list_0)) + " +- " + str(np.std(mse_list_0)))
            print("Average In-Range MSE (SPv1): " + str(np.mean(mse_list_1)) + " +- " + str(np.std(mse_list_1)))
            print("Average In-Range MSE (SPv2): " + str(np.mean(mse_list_2)) + " +- " + str(np.std(mse_list_2)))
            print("Average In-Range NLL: " + str(np.mean(nll_list)) + " +- " + str(np.std(nll_list)))
            print("----------------------------------------------------------------------------")
        else:
            print("----------------------------------------------------------------------------")
            print("Average Out-of-Range MSE (GP): " + str(np.mean(mse_list_0)) + " +- " + str(np.std(mse_list_0)))
            print("Average Out-of-Range MSE (SPv1): " + str(np.mean(mse_list_1)) + " +- " + str(np.std(mse_list_1)))
            print("Average Out-of-Range MSE (SPv2): " + str(np.mean(mse_list_2)) + " +- " + str(np.std(mse_list_2)))
            print("Average Out-of-Range NLL: " + str(np.mean(nll_list)) + " +- " + str(np.std(nll_list)))
            print("----------------------------------------------------------------------------")



    def save_checkpoint(self):
        gp_state_dict         = self.Base_GP_Model.state_dict()
        likelihood_state_dict = self.base_likelihood.state_dict()
        nn_state_dict         = self.Backbone.state_dict()
        square_dict           = self.SquareNet.state_dict()

        torch.save({'gp': gp_state_dict, 
                    'likelihood': likelihood_state_dict, 
                    'net': nn_state_dict, 
                    'square': square_dict}, 
                    f = self.ckpt_dir)
        
    def load_checkpoint(self):
        ckpt = torch.load(self.ckpt_dir)

        self.Base_GP_Model.load_state_dict(ckpt['gp'])
        self.base_likelihood.load_state_dict(ckpt['likelihood'])
        self.Backbone.load_state_dict(ckpt['net'])
        self.SquareNet.load_state_dict(ckpt['square'])
