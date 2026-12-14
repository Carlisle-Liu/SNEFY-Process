import numpy as np
import torch
import gpytorch
import os
import pdb
import shutil
import pdb

# from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt

from model.Gaussian_Process import Exact_GP_Model
from model.Backbone import MLP, Conv3
from model.SquareNet import SquareNet
from data.Dataloader import Data_Loader
from utility.utility import squared_error, gaussian_log_likelihood
from model.kernel import snake, snake_kernel
from utility.wandb_utils import wandb_log, wandb_summary, is_bad

#torch.autograd.detect_anomaly(True)
#torch.autograd.set_detect_anomaly(True)


class ExactSPModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device
        self.SquareNet = SquareNet(self.config)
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
        if self.config.in_range == False and self.config.dataset_name in ['QMUL']:
            batch_size = 10

        train_x = torch.ones(batch_size, self.config.data_dim)
        train_y = torch.ones(batch_size)

        self.Base_GP_Model = Exact_GP_Model(train_x = train_x,
                                            train_y = train_y,
                                            likelihood = self.base_likelihood,
                                            config = self.config)


    def init_valid_log(self):
        if self.config.dataset_name in ['sines', 'mixed_noise_sines', 'NDX100', 'EEG', 'Power']:
            self.results = {
                "best_id_nll": np.inf,
                "best_ood_nll": np.inf,
                "best_balanced_nll": np.inf,
                "best_id_epoch": 0,
                "best_ood_epoch": 0,
                "best_balanced_epoch": 0
            }
        elif self.config.dataset_name in ['QMUL']:
            self.results = {
                "best_nll": np.inf,
                "best_epoch": 0,
            }
        else:
            raise NameError("Evaluation on [{}] dataset is not supported.".format(config.dataset_name))

        
    def setup_mode(self, mode):
        if mode == 'train':
            self.SquareNet.train(), self.Base_GP_Model.train(), self.Backbone.train()
        elif mode == 'eval':
            self.SquareNet.eval(), self.Base_GP_Model.eval(), self.Backbone.eval()
        else:
            raise TypeError("{} mode is not supported in SNEFY Process.".format(mode))
        self.SquareNet.mode = mode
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



    def expectation(self, GP_pred, feature, num_samples = 10000, h = None, hargs = []):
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
        self.config.mode = "train"
        self.init_valid_log()

        self.setup_mode('train')
        train_data_loader = Data_Loader(config = self.config)
        
        nll_list = list()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.base_likelihood, self.Base_GP_Model)

        nan_step = None       # First iteration at which the loss became NaN/Inf.
        grad_nan_step = None  # First iteration with a NaN/Inf gradient.
        n_grad_skips = 0      # Number of steps skipped due to non-finite grads.
        log_int = max(1, getattr(self.config, "wandb_log_int", 1))
        grad_clip = getattr(self.config, "grad_clip", 0.0)
        skip_nonfinite = getattr(self.config, "skip_nonfinite_grad", False)
        ckpt_int = max(0, int(getattr(self.config, "ckpt_int", 0)))

        # Optional full-resolution per-iteration diagnostics dump (set via env).
        grad_csv = os.environ.get("SNEFY_GRAD_CSV")
        grad_fh = open(grad_csv, "w") if grad_csv else None
        if grad_fh:
            grad_fh.write("step,loss,nll_g,nll_s,grad_norm,grad_bad,gp_noise,sn_noise\n")

        pbar = tqdm(range(1, self.config.iter_train + 1), mininterval = 1)
        pbar.set_description("SNEFY Process - Training")
        for epoch in pbar:
            optimiser.zero_grad()
            ## Sample a batch of training data.
            inputs, labels = train_data_loader.sample_data()

            ## Obtain inputs' latent representations.
            z = self.Backbone(inputs)

            ## Compute GP's posterior predictive distribution.
            self.Base_GP_Model.set_train_data(inputs = z, targets = labels, strict = False)
            GP_pred = self.Base_GP_Model(z)

            ## Compute NLL from GP and SP.
            nll_g = - mll(GP_pred, self.Base_GP_Model.train_targets)

            nll_s = self.SquareNet.compute_NLL(feature = z, label = labels)
            loss  = nll_g + nll_s

            loss.backward()

            # --- Gradient diagnostics (after backward, before the optimiser step) ---
            # A NaN/Inf gradient corrupts the step and produces a loss spike on the
            # following iteration even when the loss value itself stays finite.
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
            # Skip the step on a non-finite gradient so one bad batch cannot
            # corrupt the weights; otherwise optionally clip the gradient norm.
            if skip_nonfinite and grad_bad:
                n_grad_skips += 1  # Leave weights unchanged; grads cleared next iter.
            else:
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.parameters(), grad_clip)
                optimiser.step()

            noise = self.Base_GP_Model.likelihood.noise.item()
            try:
                sn_noise = float(self.SquareNet._train_noise())
            except Exception:
                sn_noise = float("nan")
            loss_val = loss.item()
            nll_g_val = nll_g.item()
            nll_s_val = nll_s.item()
            pbar.set_postfix({'NLL_G': round(nll_g_val, 3),
                              'NLL_S': round(nll_s_val, 3),
                              'Noise': round(noise, 3)},
                             refresh = False)

            # Record the first iteration where training diverged (NaN/Inf loss).
            if nan_step is None and is_bad(loss_val):
                nan_step = epoch
                wandb_summary(self.config, {"train/nan_detected": True,
                                            "train/nan_first_step": epoch})

            if grad_fh:
                grad_fh.write("{},{},{},{},{},{},{},{}\n".format(
                    epoch, loss_val, nll_g_val, nll_s_val,
                    grad_norm, int(grad_bad), noise, sn_noise))

            if epoch % log_int == 0 or is_bad(loss_val) or grad_bad:
                wandb_log(self.config,
                          {"train/loss": loss_val,
                           "train/nll_g": nll_g_val,
                           "train/nll_s": nll_s_val,
                           "train/gp_noise": noise,
                           "train/grad_norm": grad_norm,
                           "train/grad_bad": int(grad_bad)},
                          step = epoch)

            if epoch % self.config.valid_int == 0:
                self.validate(epoch = epoch)

            # Periodic checkpoint for post-hoc evaluation (no in-loop eval needed).
            if ckpt_int and epoch % ckpt_int == 0:
                self.save_checkpoint(model_name = "{}_step{}".format(self.config.exp_name, epoch))

        if nan_step is None:
            wandb_summary(self.config, {"train/nan_detected": False})
        if grad_nan_step is None:
            wandb_summary(self.config, {"train/grad_nan_detected": False})
        wandb_summary(self.config, {"train/n_grad_skips": n_grad_skips})
        if grad_fh:
            grad_fh.close()

        self.save_checkpoint()


    def validate(self, epoch):
        # Use a lighter eval budget during periodic validation (if configured),
        # so monitoring does not dominate training time.
        orig_iter_test = self.config.iter_test
        vit = getattr(self.config, "valid_iter_test", 0)
        if vit and vit > 0:
            self.config.iter_test = vit

        if self.config.dataset_name in ['sines', 'mixed_noise_sines', 'NDX100', 'EEG', 'Power']:
            # Train on only in-distribution data, and evaluate on both in-distribution and out-of-distribution data.
            cur_id_nll = self.evaluate(require_results = True)
            if cur_id_nll < self.results["best_id_nll"]:
                self.results["best_id_nll"] = cur_id_nll
                self.results["best_id_epoch"] = epoch
                self.save_checkpoint(model_name = self.config.exp_name + "_best_id")
            self.config.in_range = False

            cur_ood_nll = self.evaluate(require_results = True)
            if cur_ood_nll < self.results["best_ood_nll"]:
                self.results["best_ood_nll"] = cur_ood_nll
                self.results["best_ood_epoch"] = epoch
                self.save_checkpoint(model_name = self.config.exp_name + "_best_ood")
            self.config.in_range = True

            cur_balanced_nll = cur_id_nll + cur_ood_nll
            if cur_balanced_nll < self.results["best_balanced_nll"]:
                self.results["best_balanced_nll"] = cur_balanced_nll
                self.results["best_balanced_epoch"] = epoch
                self.save_checkpoint(model_name = self.config.exp_name + "_best_balanced")

            wandb_log(self.config,
                      {"val/id_nll": cur_id_nll,
                       "val/ood_nll": cur_ood_nll,
                       "val/balanced_nll": cur_balanced_nll},
                      step = epoch)

            # Optional CSV sink for the periodic-eval curve (used for W&B-free runs
            # that trace NLL vs step to find the best training length).
            val_csv = os.environ.get("SNEFY_VAL_CSV")
            if val_csv:
                newf = not os.path.exists(val_csv)
                with open(val_csv, "a") as vfh:
                    if newf:
                        vfh.write("step,id_nll,ood_nll,balanced_nll\n")
                    vfh.write("{},{},{},{}\n".format(
                        epoch, float(cur_id_nll), float(cur_ood_nll), float(cur_balanced_nll)))

        elif self.config.dataset_name in ['QMUL']:
            # In-distribution and out-of-distribution experiments on QMUL dataset are independent.
            cur_nll = self.evaluate(require_results = True)
            if cur_nll < self.results["best_nll"]:
                self.results["best_nll"] = cur_nll
                self.results["best_epoch"] = epoch
                self.save_checkpoint(model_name = self.config.exp_name + "_best")

            wandb_log(self.config, {"val/nll": cur_nll}, step = epoch)
        else:
            raise NameError("Evaluation on [{}] dataset is not supported.".format(self.config.dataset_name))

        self.config.iter_test = orig_iter_test
        self.setup_mode('train')

            
    def evaluate(self, model_name = None, require_results = False, loop_results = False):
        self.config.mode = "eval"

        if model_name:
            self.load_checkpoint(model_name = model_name)
        
        self.setup_mode('eval')
        test_data_loader = Data_Loader(config = self.config)

        criterion = torch.nn.MSELoss()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.base_likelihood, self.Base_GP_Model)

        # mse_list_0 = list()
        # mse_list_1 = list()
        # mse_list_2 = list()
        nll_list = list()
        pbar = tqdm(range(self.config.iter_test), mininterval = 1)
        pbar.set_description("SNEFY Process - Evaluation ({})".format("In-Range" if self.config.in_range
                                                                      else "Out-of-Range"))

        for epoch in pbar:
            x_support, y_support, x_query, y_query = test_data_loader.sample_data()

            ## Update the GP's support data.
            z_support = self.Backbone(x_support).detach()
            self.Base_GP_Model.train()
            self.Base_GP_Model.set_train_data(inputs = z_support, targets = y_support, strict = False)  
            self.Base_GP_Model.eval()

            ## Obtain inputs' latent representations
            z_query = self.Backbone(x_query).detach()

            # ## Compute GP's posterior predictive distribution.
            # GP_pred = self.Base_GP_Model(z_query)

            # ## Compute Mean Squared Error.
            # mse_list_2.append(criterion(self.expectation(GP_pred = GP_pred, 
            #                                              feature = z_query), 
            #                                              y_query).item())
            
            # mse_list_1.append(torch.mean(self.expectation(GP_pred = GP_pred, 
            #                                               feature = z_query,
            #                                               h = squared_error, 
            #                                               hargs = y_query)).item())

            # mse_list_0.append(criterion(GP_pred.mean, y_query).item())

            ## Compute NLL from GP and SP.
            nll_g = - mll(self.Base_GP_Model(z_query), y_query)
            nll_s = self.SquareNet.compute_NLL(feature = z_query, label = y_query)
            nll = nll_g + nll_s
            nll_list.append(nll.item())

        mean_nll = np.mean(nll_list)
        std_nll = np.std(nll_list)
        print("-------------------------------------------------------------------------------------")
        print("Average {} NLL: ".format("In-Range" if self.config.in_range else "Out-of-Range") +
                                        str(mean_nll) + " +- " + str(std_nll))
        print("-------------------------------------------------------------------------------------")

        # Record the final (standalone) evaluation as run summary values.
        if not require_results and not loop_results:
            tag = "in_range" if self.config.in_range else "out_range"
            wandb_summary(self.config,
                          {"eval/{}_nll_mean".format(tag): mean_nll,
                           "eval/{}_nll_std".format(tag): std_nll})

        if require_results:
            return mean_nll

        if loop_results:
            return nll_list


    def save_checkpoint(self, model_name = None):
        """
        Save the model to the corresponding experiment directory.

        Args:
            str (model_name): save the checkpoint with [model_name] if provided.
        """
        gp_state_dict         = self.Base_GP_Model.state_dict()
        likelihood_state_dict = self.base_likelihood.state_dict()
        nn_state_dict         = self.Backbone.state_dict()
        square_dict           = self.SquareNet.state_dict()

        if model_name is not None:
            model_path = os.path.join(self.exp_dir, model_name)
        else:
            model_path = os.path.join(self.exp_dir, self.config.exp_name)

        torch.save({'gp': gp_state_dict, 
                    'likelihood': likelihood_state_dict, 
                    'net': nn_state_dict, 
                    'square': square_dict}, 
                    f = model_path)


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
        self.SquareNet.load_state_dict(ckpt['square'])














class VariationalSPModel(torch.nn.Module):
    """
    Variational model of the form 
            f(x) = w.T @ gamma(x),
    where w.T is a SNEFY random vector and gamma is a feature mapping.

    The SNEFY distribution over w has fixed base measure and hidden layer,
    and the parameter M is allowed to be learnt. We use generalised variational
    inference to learn the parameter distribution. The predictive distribution
    is SNEFY and available in closed-form.
    """
    def __init__(self, config, log_likelihood=None):
        super().__init__()
        assert config.SN_dim_latent >= config.SN_dim_out

        self.config = config
        self._init_ll(log_likelihood)
        self.parameter_dist = SNEFYParameter(config)
        self.Backbone = MLP(self.config) 
        self.create_exp_dir()
        self.const_fun = torch.nn.Parameter(torch.Tensor([0.]))

    def _init_ll(self, log_likelihood):
        """
        log_likelihood is the function log p(y | f(x)), where f(x) is a sample 
        evaluation of the variational snefy process, and y is the observation.

        y has N elements and f(x) has N elements. Return result has N elements
        """
        if log_likelihood is None:
            # Default to Gaussian likelihood
            self.ll = gaussian_log_likelihood

    def mll(self, y, feature, num_samples=1000):
        """
        Marginal log likelihood, p(y|x), estimated via importance sampling.

        feature is gamma(x)
        """
        def h(f, y):
            #ret = torch.prod(torch.exp(self.ll(f, y)), dim=1).reshape((-1,1))
            #return ret
            return torch.exp(torch.sum(self.ll(f,y), dim=1)).reshape((-1,1))

        def log_h(f, y):
            return (torch.sum(self.ll(f,y), dim=1)).reshape((-1,1))

        ll = self.log_expectation(feature, log_h=log_h,
            log_hargs=y, num_samples=num_samples)
        
        return torch.sum(ll)/y.shape[0]

    def expectation(self, feature, num_samples = 10000, h = None, hargs = []):
        """
        Estimate the expected value of h(w.T @ gamma(x)), where gamma(x) is
        given as feature.
        """
        samples = torch.normal(0, 1, (num_samples, feature.shape[1]))
        squared_net = self.parameter_dist.squared_net(samples)

        f = samples @ feature.T + self.const_fun
        if h is None:
            h_eval = f
        else:
            h_eval = h(f, hargs)

        SP_pred = squared_net * h_eval.T
        mean = (torch.sum(SP_pred, dim = 1) / num_samples).reshape((-1), )
        return mean

    def log_expectation(self, feature, num_samples = 10000, log_h = None,
            log_hargs = []):
        """
        Estimate the expected value of 
        h(w.T @ gamma(x)) = exp(log_h(w.T @ gamma(x)))
        where gamma(x) is the given feature
        """
        samples = torch.normal(0, 1, (num_samples, feature.shape[1]))
        squared_net = self.parameter_dist.squared_net(samples)

        f = samples @ feature.T + self.const_fun
        if log_h is None:
            log_h_eval = torch.log(f)
        else:
            log_h_eval = log_h(f, log_hargs)

        SP_pred = torch.log(squared_net) + log_h_eval.T
        #mean = (torch.sum(SP_pred, dim = 1) / num_samples).reshape((-1), )
        log_expectation = (torch.logsumexp(SP_pred, dim=1) - \
                np.log(num_samples)).reshape((-1),)
        return log_expectation

    def setup_mode(self, mode):
        if mode == 'train':
            self.Backbone.train()
            for param in self.parameter_dist.parameters():
                param.requires_grad = True
                self.const_fun.requires_grad = True
        elif mode == 'eval':
            # NOTE: VARIATIONAL INFERENCE REQUIRES OPTIMISING M AT INFERENCE!
            self.Backbone.eval() 
            for param in self.parameter_dist.readout.parameters():
                param.requires_grad = True
            for param in self.parameter_dist.hidden.parameters():
                param.requires_grad = False
            self.const_fun.requires_grad = False
            self.parameter_dist.a.requires_grad = False
            self.parameter_dist.first_moment()
            self.parameter_dist.second_moment()
        else:
            raise TypeError("{} mode is not supported in SNEFY Process.".format(mode))
    
    def variational_posterior(self, x_support, y_support, V0):
        """
        Compute the variational posterior predictive distribution.
        This minimises the variational objective with respect to the
        variational parameter distribution, and then pushes to the predictive
        """
        reg_scale = 0
        # First reset the parameter to be the same as the prior
        #self.parameter_dist.readout.weight = torch.nn.Parameter(V0.detach())
        self.parameter_dist.readout.weight = \
            torch.nn.Parameter(torch.normal(mean=0, std=1, 
                size=(V0.shape[0],V0.shape[1])))

        self.setup_mode('eval')
        
        optimiser = torch.optim.Adam(self.parameter_dist.parameters())
        
        ## Compute gamma(x) for support 
        z_support = self.Backbone(x_support).detach()
            
        for epoch in range(self.config.iter_varpost):
            optimiser.zero_grad()
            fit = -self.mll(y_support, z_support, num_samples=1000) 
            reg = self.parameter_dist.conf_squared_hellinger(V0.detach())*reg_scale
            #reg = self.parameter_dist.renyi(V0.detach())*reg_scale
            #print(reg)
            loss = fit + reg
            #print('loss')
            #print(fit)
            #print(reg)
            loss.backward()

            optimiser.step()
            #pbar.set_postfix({'NLL': round(loss.item(), 3)})

    def create_exp_dir(self):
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


    def train(self, optimiser, config):
        # setup_seed(config.train_seed)
        self.setup_mode('train')
        D_Loader = Data_Loader(config = config)
        
        loss_list = list()

        pbar = tqdm(range(config.iter_train))
        pbar.set_description("Training")
        for epoch in pbar:
            optimiser.zero_grad()
            ## Sample a batch of training data.
            inputs, labels = D_Loader.sample_data()

            ## Obtain inputs' latent representations.
            z = self.Backbone(inputs)

            ## Compute NLL
            loss = -self.mll(labels, z, num_samples=10000)
            loss.backward()
            optimiser.step()
            pbar.set_postfix({'NLL': round(loss.item(), 3)})

            if config.plot_train:
                loss_list.append(loss.item())

                if (epoch % 1000) == 0:
                    plt.plot(loss_list)
                    plt.savefig('loss_' + str(epoch).zfill(4) + '.png')
                    plt.close()

        self.save_checkpoint()
            
    def eval(self, config):
        # setup_seed(config.test_seed)
        self.load_checkpoint()
        self.setup_mode('eval')
        # sines = sines_data_loader(config = config)
        data_loader = Data_Loader(config = config)

        criterion = torch.nn.MSELoss()

        mse_list_1 = list()
        mse_list_2 = list()
        nll_list = list()
        pbar = tqdm(range(config.iter_test))
        pbar.set_description("Testing: In-Range")

        # Use the M previously optimised as the prior regularisation
        V0 = self.parameter_dist.readout.weight.detach()
        #V0 = torch.eye(self.parameter_dist.readout.weight.shape[0],
        #        self.parameter_dist.readout.weight.shape[1])

        for epoch in pbar:
            x_support, y_support, x_query, y_query = data_loader.sample_data()

            ## Obtain inputs' latent representations
            z_query = self.Backbone(x_query).detach()

            self.parameter_dist.readout.weight = torch.nn.Parameter(V0)
            nll = -self.mll(y_query, z_query, num_samples=10000)

            # Find the variational posterior
            self.variational_posterior(x_support, y_support, V0)

            ## Compute Mean Squared Error.
            mse1 = torch.mean(self.expectation(feature = z_query,
                                                              h = squared_error, 
                                                              hargs = y_query)).item()
            mse_list_1.append(mse1)

            mse2 = criterion(self.expectation(feature = z_query), 
                                                             y_query).item()
            mse_list_2.append(mse2)
            
            nll_list.append(nll.item())

        if config.in_range:
            print("----------------------------------------------------------------------------")
            print("Average In-Range MSE (SPv1): " + str(np.mean(mse_list_1)) + " +- " + str(np.std(mse_list_1)))
            print("Average In-Range MSE (SPv2): " + str(np.mean(mse_list_2)) + " +- " + str(np.std(mse_list_2)))
            print("Average In-Range NLL: " + str(np.mean(nll_list)) + " +- " + str(np.std(nll_list)))
            print("----------------------------------------------------------------------------")
        else:
            print("----------------------------------------------------------------------------")
            print("Average Out-of-Range MSE (SPv1): " + str(np.mean(mse_list_1)) + " +- " + str(np.std(mse_list_1)))
            print("Average Out-of-Range MSE (SPv2): " + str(np.mean(mse_list_2)) + " +- " + str(np.std(mse_list_2)))
            print("Average Out-of-Range NLL: " + str(np.mean(nll_list)) + " +- " + str(np.std(nll_list)))
            print("----------------------------------------------------------------------------")


    def save_checkpoint(self):
        nn_state_dict         = self.Backbone.state_dict()
        #TODO: also save params of self (M)

        torch.save({'net': nn_state_dict}, f = self.ckpt_dir)
        
    def load_checkpoint(self):
        ckpt = torch.load(self.ckpt_dir)

        #TODO: also load params of self (M)
        self.Backbone.load_state_dict(ckpt['net'])


class SNEFYParameter(torch.nn.Module):
    """
    SNEFY parameter distribution for use in a variational model.

    Assumptions:
    - Squared net domain is R^d
    - Squared net activation is snake
    - Squared net base measure is standard Gaussian
    - The hidden layer is randomly initialised and fixed.
    - The readout layer is trainable.

    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self._init_params(config)

    def _init_params(self, config):
        self.hidden = torch.nn.Linear(config.data_dim, config.SN_dim_latent,
                bias=True)
        self.hidden.weight = torch.nn.Parameter(self.hidden.weight)
        self.readout = torch.nn.Linear(config.SN_dim_latent, config.SN_dim_out,
                bias=False)
        self.a = torch.nn.Parameter(torch.Tensor([0.5]))

        #self.hidden.requires_grad = False
        #self.a.requires_grad = False
        # Since the hidden layer is fixed, we can just compute the kernel once
        # and save it


    def squared_net(self, omega):
        self.K = self.kernel(self.hidden.weight, self.hidden.weight,
                self.hidden.bias[:,None], self.hidden.bias[:,None])
        z = torch.sum(self.K * self.M())
        return torch.norm(self.readout(self.act(self.hidden(omega))), p=2,
                dim=-1)**2/z
    
    def act(self, z):
        return snake(z, self.a)

    def kernel(self, W1, W2, B1, B2):
        return snake_kernel(W1, W2, B1, B2, self.a)

    def M(self):
        return self.readout.weight.T @ self.readout.weight

    def U(self, V=None):
        if V is None:
            V = self.readout.weight
            M = self.M()
        else:
            M = V.T @ V
        
        #vec1, vals, vec2 = torch.linalg.svd(V.T)
        #sqrt_M = vec1 @ torch.diag(vals) @ vec1.T
        
        vals, vecs = torch.linalg.eigh(M)
        sqrt_M = vecs @ torch.diag(torch.sqrt(torch.clip(vals, 0))) @ vecs.T

        self.K = self.kernel(self.hidden.weight, self.hidden.weight,
                self.hidden.bias[:,None], self.hidden.bias[:,None])

        return sqrt_M/torch.sqrt(torch.sum(M * self.K)/4)

    def first_moment(self):
        """
        The expected value of snake(Wx + b) with a standard Gaussian base
        measure on x
        """
        W_sq = torch.linalg.norm(self.hidden.weight, dim=1)**2

        term = torch.cos(2*self.a*self.hidden.bias)*\
                torch.exp(-2*self.a**2*W_sq)
        self.C1 = self.hidden.bias + 1/(2*self.a)*(1 - term)
        return self.C1

    def second_moment(self):
        """
        The variance of snake(Wx + b) with a standard Gaussian base
        measure on x
        """
        #C1 = self.first_moment().reshape((-1,1))
        C1 = self.C1.reshape((-1,1))
        self.K = self.kernel(self.hidden.weight, self.hidden.weight,
                self.hidden.bias[:,None], self.hidden.bias[:,None])

        self.C2 = (self.K - C1@C1.T)[0,:,:]

    def conf_squared_hellinger(self, V0):
        """
        Compute closed form Hellinger distance up to a conformal transformation
        between self and SNEFY with parameter M0. The conformal transformation
        depends on M0, but not M. This is just a Bregman divergence between
        parameters M and M0.
        """
        M = self.M()
        U0 = self.U(V0) # The parameter of the regularisation 
        U = self.U() # The parameter of self

        #C1 = self.first_moment()
        #C2 = self.second_moment()
        C1 = self.C1
        C2 = self.C2
        
        U_sq = U @ U.T
        U0_sq = U0 @ U0.T

        sqrt = torch.sqrt(1 - 1/4*torch.sum(U_sq*C2))
        sqrt0 = torch.sqrt(1 - 1/4*torch.sum(U0_sq*C2))

        # alpha of self
        alpha = 2 + torch.sum(U*C1) - 2 *sqrt

        # alpha and gradient of alpha of the regularisation
        alpha0 = 2 + torch.sum(U0*C1) - 2 *sqrt0
        
        #TODO: Check maths here
        grad_alpha0 = C1 + 1/2*(C2 @ U0)/ sqrt0

        # Bregman divergence generated by alpha
        bregman = alpha - alpha0 - torch.sum(grad_alpha0 * (U - U0))

        # f divergence is a conformal transformation of Bregman
        #f_div = norm_constant(escort) * bregman 
        # where norm_constant(escort) is the normalising constant of the 
        # escort distribution of the regulariser, which depends on U0 but not
        # U. Crucially, this is constant w.r.t the parameters U and M
        return bregman
    
    def renyi(self, V0):
        """
        Compute Renyi alpha divergence, up to additive constant, for alpha=0.5
        """
        alpha_div = self.conf_squared_hellinger(V0)# Up to multiplicative constant
        renyi = -2 * torch.log(1 - 1/4* alpha_div)
        return renyi

