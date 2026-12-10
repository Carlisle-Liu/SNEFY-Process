import numpy as np
import torch
import gpytorch
import os
import pdb
import shutil

# from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt

from model.Gaussian_Process import Exact_GP_Model
from model.Backbone import MLP, Conv3
from data.Dataloader import Data_Loader
from utility.utility import squared_error
from utility.wandb_utils import wandb_log, wandb_summary, is_bad


class DKT(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device
        self.Init_GP_Model()
        self.Init_Backbone()
        self.create_exp_dir()


    def Init_Backbone(self):
        if self.config.dataset_name in ['QMUL']:
            self.Backbone = Conv3(config = self.config)
        elif self.config.dataset_name in ['sines', 'mixed_noise_sines', 'NDX100', 'EEG', 'Power']:
            self.Backbone = MLP(config = self.config)
    

    def Init_GP_Model(self):
        self.base_likelihood = gpytorch.likelihoods.GaussianLikelihood()

        batch_size = self.config.train_batch_size

        # Setup the batch size for out-of-range evaluation of QMUL dataset.
        if self.config.in_range == False and self.config.dataset_name in ['QMUL']:
            batch_size = 10

        train_x = torch.ones(batch_size, self.config.data_dim)
        train_y = torch.ones(batch_size)

        self.Base_GP_Model = Exact_GP_Model(train_x = train_x,
                                            train_y = train_y,
                                            likelihood = self.base_likelihood,
                                            config = self.config)
        

    def setup_mode(self, mode):
        if mode == 'train':
            self.Base_GP_Model.train(), self.Backbone.train()
        elif mode == 'eval':
            self.Base_GP_Model.eval(), self.Backbone.eval()
        else:
            raise TypeError("{} mode is not supported in SNEFY Process.".format(mode))
        self.to(self.device)


    def create_exp_dir(self):
        """
        Create an experiment directory with the following format.
        ./experiment/[dataset_name]/[model]/[exp_name]/....

        For QMUL dataset, the experiment directory is further split into in-distribution (in_d) 
        and out-of-distribution (out_d) sub-directories.
        ./experiment/QMUL/[model]/[exp_name]/[in_d / out_d]/....
        """
        # Only QMUL has independent experiments on in-distribution and out-of-distribution data.
        if self.config.dataset_name in ['sines', 'mixed_noise_sines', 'NDX100', 'EEG', 'Power']:
            exp_dir = os.path.join("./experiment", 
                                   self.config.dataset_name, 
                                   self.config.model, 
                                   self.config.exp_name)
        elif self.config.dataset_name in ['QMUL']:
            sub_dir_name = "in_d" if self.config.in_range else "out_d"
            exp_dir = os.path.join("./experiment", 
                                   self.config.dataset_name, 
                                   self.config.model, 
                                   self.config.exp_name, 
                                   sub_dir_name)

        # If the directory already exists, prompt to re-name / abort the experiment.
        while os.path.exists(exp_dir) and self.config.train_model:
            if self.config.overwrite:
                shutil.rmtree(exp_dir)
                break
            new_exp_name = str(input("\nCheckpoint already exists. Type [OW] to overwrite, or [NEW_EXP_NAME] to rename.\n"))
            if new_exp_name == 'OW':
                shutil.rmtree(exp_dir)
            else:
                exp_dir = os.path.join("./experiment", self.config.dataset_name, new_exp_name)
        
        # Create experiment directory if it does not yet exist.
        if not os.path.exists(exp_dir):
            os.makedirs(exp_dir)
        self.exp_dir = exp_dir

    # def init_ckpt_dir(self):
    #     ckpt_dir = os.path.join("./experiment", self.config.dataset_name, self.config.exp_name)

    #     dataset_subdir = os.path.join("./experiment", self.config.dataset_name)
    #     if not os.path.exists(dataset_subdir):
    #         os.makedirs(dataset_subdir)

    #     while os.path.exists(ckpt_dir) and self.config.train_model:
    #         decision = str(input("\nCheckpoint already exists. Type [OW] to overwrite, or [NEW_EXP_NAME] to rename.\n"))
    #         if decision == 'OW':
    #             break
    #         else:
    #             ckpt_dir = os.path.join("./experiment", self.config.dataset_name, decision)
    #     self.ckpt_dir = ckpt_dir


    def train(self, optimiser, config):
        self.config.mode = "train"

        self.setup_mode('train')
        data_loader = Data_Loader(config = config)
        
        nll_list = list()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.base_likelihood, self.Base_GP_Model)

        nan_step = None       # First iteration at which the loss became NaN/Inf.
        grad_nan_step = None  # First iteration with a NaN/Inf gradient.
        n_grad_skips = 0      # Number of steps skipped due to non-finite grads.
        log_int = max(1, getattr(self.config, "wandb_log_int", 1))
        grad_clip = getattr(self.config, "grad_clip", 0.0)
        skip_nonfinite = getattr(self.config, "skip_nonfinite_grad", False)

        grad_csv = os.environ.get("SNEFY_GRAD_CSV")
        grad_fh = open(grad_csv, "w") if grad_csv else None
        if grad_fh:
            grad_fh.write("step,loss,grad_norm,grad_bad,gp_noise\n")

        pbar = tqdm(range(1, self.config.iter_train + 1), mininterval = 1)
        pbar.set_description("Guassian Process - Training")
        for epoch in pbar:
            optimiser.zero_grad()
            ## Sample a batch of training data.
            inputs, labels = data_loader.sample_data()

            ## Obtain inputs' latent representations.
            z = self.Backbone(inputs)

            ## Compute GP's posterior predictive distribution.
            self.Base_GP_Model.set_train_data(inputs = z, targets = labels)
            GP_pred = self.Base_GP_Model(z)

            ## Compute NLL from GP and SP.
            loss = - mll(GP_pred, self.Base_GP_Model.train_targets)

            loss.backward()

            # --- Gradient diagnostics (after backward, before the optimiser step) ---
            grad_sq = 0.0
            grad_bad = False
            for p in self.parameters():
                if p.grad is not None:
                    g = p.grad.detach()
                    if not torch.isfinite(g).all():
                        grad_bad = True
                    grad_sq += float(g.pow(2).sum())
            grad_norm = grad_sq ** 0.5
            if grad_bad and grad_nan_step is None:
                grad_nan_step = epoch
                wandb_summary(self.config, {"train/grad_nan_detected": True,
                                            "train/grad_nan_first_step": epoch})

            # --- Stability guards (optional; both disabled by default) ---
            if skip_nonfinite and grad_bad:
                n_grad_skips += 1
            else:
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.parameters(), grad_clip)
                optimiser.step()

            noise = self.Base_GP_Model.likelihood.noise.item()
            loss_val = loss.item()
            pbar.set_postfix({'NLL': round(loss_val, 3),
                              'Noise': round(noise, 3)},
                              refresh = False)

            if nan_step is None and is_bad(loss_val):
                nan_step = epoch
                wandb_summary(self.config, {"train/nan_detected": True,
                                            "train/nan_first_step": epoch})

            if grad_fh:
                grad_fh.write("{},{},{},{},{}\n".format(
                    epoch, loss_val, grad_norm, int(grad_bad), noise))

            if epoch % log_int == 0 or is_bad(loss_val) or grad_bad:
                wandb_log(self.config,
                          {"train/loss": loss_val, "train/gp_noise": noise,
                           "train/grad_norm": grad_norm, "train/grad_bad": int(grad_bad)},
                          step = epoch)

            if config.plot_train:
                nll_list.append(loss.item())
                if (epoch % 1000) == 0:
                    plt.plot(nll_list)
                    plt.savefig('nll_' + str(epoch).zfill(4) + '.png')
                    plt.close()

        if nan_step is None:
            wandb_summary(self.config, {"train/nan_detected": False})
        if grad_nan_step is None:
            wandb_summary(self.config, {"train/grad_nan_detected": False})
        wandb_summary(self.config, {"train/n_grad_skips": n_grad_skips})
        if grad_fh:
            grad_fh.close()

        self.save_checkpoint()

    def evaluate(self, model_name = None, require_results = False, loop_results = False):
        # setup_seed(config.eval_seed)
        self.config.mode = "eval"

        if model_name:
            self.load_checkpoint(model_name = model_name)

        self.setup_mode('eval')
        data_loader = Data_Loader(config = self.config)

        criterion = torch.nn.MSELoss()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.base_likelihood, self.Base_GP_Model)

        mse_list_0 = list()
        mse_list_1 = list()
        mse_list_2 = list()
        nll_list = list()
        # pbar = tqdm(range(self.config.iter_test))
        # if self.config.in_range:
        #     pbar.set_description("DKT - Testing (In-Range)")
        # else:
        #     pbar.set_description("DKT - Testing (Out-of-Range)")
        pbar = tqdm(range(self.config.iter_test), mininterval = 1)
        pbar.set_description("Gaussian Process - Evaluation ({})".format("In-Range" if self.config.in_range
                                                                      else "Out-of-Range"))
        for epoch in pbar:
            x_support, y_support, x_query, y_query = data_loader.sample_data()

            ## Update the GP's support data.
            z_support = self.Backbone(x_support).detach()
            self.Base_GP_Model.train()
            self.Base_GP_Model.set_train_data(inputs=z_support, targets=y_support, strict=False)  
            self.Base_GP_Model.eval()

            ## Obtain inputs' latent representations
            z_query = self.Backbone(x_query).detach()

            ## Compute GP's posterior predictive distribution.
            GP_pred = self.Base_GP_Model(z_query)


            # ## Compute Mean Squared Error.
            # mse_list_2.append(criterion(torch.mean(GP_pred.rsample(torch.Size([10000]))),
            #                             y_query).item())
            
            # mse_list_1.append(torch.mean(squared_error(GP_pred.rsample(torch.Size([10000])),
            #                                            y_query)).item())
            
            # mse_list_0.append(criterion(GP_pred.mean, y_query).item())

            ## Compute NLL from GP and SP.
            nll = - mll(self.Base_GP_Model(z_query), y_query)
            nll_list.append(nll.item())

        if loop_results:
            return nll_list

        mean_nll = np.mean(nll_list)
        std_nll = np.std(nll_list)
        tag = "in_range" if self.config.in_range else "out_range"
        wandb_summary(self.config,
                      {"eval/{}_nll_mean".format(tag): mean_nll,
                       "eval/{}_nll_std".format(tag): std_nll})

        if self.config.in_range:
            print("----------------------------------------------------------------------------")
            print("Average In-Range NLL: " + str(mean_nll) + " +- " + str(std_nll))
            print("----------------------------------------------------------------------------")
        else:
            print("----------------------------------------------------------------------------")
            print("Average Out-of-Range NLL: " + str(mean_nll) + " +- " + str(std_nll))
            print("----------------------------------------------------------------------------")


    def save_checkpoint(self, model_name = None):
        """
        Save the model to the corresponding experiment directory.

        Args:
            str (model_name): save the checkpoint with [model_name] if provided.
        """
        gp_state_dict         = self.Base_GP_Model.state_dict()
        likelihood_state_dict = self.base_likelihood.state_dict()
        nn_state_dict         = self.Backbone.state_dict()

        if model_name is not None:
            model_path = os.path.join(self.exp_dir, model_name)
        else:
            model_path = os.path.join(self.exp_dir, self.config.exp_name)

        torch.save({'gp': gp_state_dict, 
                    'likelihood': likelihood_state_dict, 
                    'net': nn_state_dict}, 
                   f = model_path)

    # def save_checkpoint(self):
    #     gp_state_dict         = self.Base_GP_Model.state_dict()
    #     likelihood_state_dict = self.base_likelihood.state_dict()
    #     nn_state_dict         = self.Backbone.state_dict()

    #     torch.save({'gp': gp_state_dict, 
    #                 'likelihood': likelihood_state_dict, 
    #                 'net': nn_state_dict}, 
    #                 f = self.ckpt_dir)
        

    def load_checkpoint(self, model_name = None):
        """
        Load model checkpoint from the corresponding experiment directory.

        Args:
            str (model_name): load the checkpoint with [model_name] if provided.
        """
        if model_name:
            ckpt = torch.load(os.path.join(self.exp_dir, model_name))
        else:
            if self.config.dataset_name in ['sines', 'mixed_noise_sines', 'NDX100', 'EEG', 'Power']:
                name_post_fix = '_best_id' if self.config.in_range else '_best_ood'
            elif self.config.dataset_name in ['QMUL']:
                name_post_fix = '_best'
            ckpt = torch.load(os.path.join(self.exp_dir, self.config.exp_name + name_post_fix))

        self.Base_GP_Model.load_state_dict(ckpt['gp'])
        self.base_likelihood.load_state_dict(ckpt['likelihood'])
        self.Backbone.load_state_dict(ckpt['net'])

    # def load_checkpoint(self):
    #     ckpt = torch.load(self.ckpt_dir)

    #     self.Base_GP_Model.load_state_dict(ckpt['gp'])
    #     self.base_likelihood.load_state_dict(ckpt['likelihood'])
    #     self.Backbone.load_state_dict(ckpt['net'])



