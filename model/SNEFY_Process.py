import numpy as np
import torch
import gpytorch
import os
import shutil

from tqdm import tqdm

from model.Gaussian_Process import ExactGPModel
from model.Backbone import MLP, Conv3
from model.SquareNet import SquareNet
from data.Dataloader import Data_Loader
from utility.wandb_utils import wandb_log, wandb_summary, is_bad

#torch.autograd.detect_anomaly(True)
#torch.autograd.set_detect_anomaly(True)


class ExactSPModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device
        self.square_net = SquareNet(self.config)
        self.init_gp_model()
        self.init_backbone()
        self.create_exp_dir()

    def init_backbone(self):
        if self.config.dataset_name in ['QMUL']:
            self.backbone = Conv3(config = self.config)
        elif self.config.dataset_name in ['sines', 'mixed_noise_sines', 'NDX100', 'EEG', 'Power']:
            self.backbone = MLP(config = self.config)

    def init_gp_model(self):
        self.base_likelihood = gpytorch.likelihoods.GaussianLikelihood()

        batch_size = self.config.train_batch_size
        if self.config.in_range == False and self.config.dataset_name in ['QMUL']:
            batch_size = 10

        train_x = torch.ones(batch_size, self.config.data_dim)
        train_y = torch.ones(batch_size)

        self.base_gp_model = ExactGPModel(train_x = train_x,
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
            self.square_net.train(), self.base_gp_model.train(), self.backbone.train()
        elif mode == 'eval':
            self.square_net.eval(), self.base_gp_model.eval(), self.backbone.eval()
        else:
            raise TypeError("{} mode is not supported in SNEFY Process.".format(mode))
        self.square_net.mode = mode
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
        self.square_net.set_nu_ddash(nu_dd = GP_pred)
        samples = GP_pred.rsample(torch.Size([num_samples]))

        if h is None:
            h_eval = samples
        else:
            h_eval = h(samples, hargs)

        SP_pred = self.square_net(samples.T, feature).reshape((-1, 1)) * h_eval
        mean = (torch.sum(SP_pred, dim = 0) / num_samples).reshape((-1), )
        return mean


    def train(self, optimiser, config):
        self.config.mode = "train"
        self.init_valid_log()

        self.setup_mode('train')
        train_data_loader = Data_Loader(config = self.config)
        
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.base_likelihood, self.base_gp_model)

        nan_step = None       # First iteration at which the loss became NaN/Inf.
        grad_nan_step = None  # First iteration with a NaN/Inf gradient.
        n_grad_skips = 0      # Number of steps skipped due to non-finite grads.
        log_int = max(1, getattr(self.config, "wandb_log_int", 1))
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
            inputs, labels = train_data_loader.sample_data()
            loss, nll_g, nll_s = self._train_loss(inputs, labels, mll)
            loss.backward()

            # Gradient diagnostics (after backward, before the optimiser step): a
            # NaN/Inf gradient corrupts the step and spikes the next iteration's loss.
            grad_norm, grad_bad = self._grad_norm_and_finiteness()
            if grad_bad and grad_nan_step is None:
                grad_nan_step = epoch
                wandb_summary(self.config, {"train/grad_nan_detected": True,
                                            "train/grad_nan_first_step": epoch})

            # Optional stability guards (skip non-finite step / clip); off by default.
            if not self._optimiser_step(optimiser, grad_bad):
                n_grad_skips += 1

            noise = self.base_gp_model.likelihood.noise.item()
            try:
                sn_noise = float(self.square_net._train_noise())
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


    def _train_loss(self, inputs, labels, mll):
        """One training forward pass -> (loss, nll_g, nll_s).

        loss is the sum of the GP marginal NLL and the SquareNet NLL.
        """
        ## Latent representation of the inputs.
        z = self.backbone(inputs)

        ## GP posterior predictive at the latents.
        self.base_gp_model.set_train_data(inputs = z, targets = labels, strict = False)
        GP_pred = self.base_gp_model(z)

        ## Combined GP + SquareNet negative log-likelihood.
        nll_g = - mll(GP_pred, self.base_gp_model.train_targets)
        nll_s = self.square_net.compute_NLL(feature = z, label = labels)
        return nll_g + nll_s, nll_g, nll_s


    def _grad_norm_and_finiteness(self):
        """Return (L2 norm of all parameter grads, whether any grad is non-finite)."""
        grad_sq = 0.0
        grad_bad = False
        for p in self.parameters():
            if p.grad is not None:
                g = p.grad.detach()
                if not torch.isfinite(g).all():
                    grad_bad = True
                grad_sq += float(g.pow(2).sum())
        return grad_sq ** 0.5, grad_bad


    def _optimiser_step(self, optimiser, grad_bad):
        """Take an optimiser step under the optional stability guards.

        Returns True if a step was taken, False if it was skipped because the
        gradient was non-finite and skip_nonfinite_grad is enabled.
        """
        skip_nonfinite = getattr(self.config, "skip_nonfinite_grad", False)
        grad_clip = getattr(self.config, "grad_clip", 0.0)
        if skip_nonfinite and grad_bad:
            return False                      # leave weights unchanged; grads cleared next iter
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.parameters(), grad_clip)
        optimiser.step()
        return True


    def _track_best(self, metric_key, epoch_key, value, epoch, ckpt_suffix):
        """Record a new best value and checkpoint it when `value` improves."""
        if value < self.results[metric_key]:
            self.results[metric_key] = value
            self.results[epoch_key] = epoch
            self.save_checkpoint(model_name = self.config.exp_name + ckpt_suffix)


    def _append_val_curve(self, epoch, id_nll, ood_nll, balanced_nll):
        """Append one row to the periodic-eval curve CSV named by SNEFY_VAL_CSV, if set.

        Used by W&B-free runs that trace NLL vs step to find the best training length.
        """
        val_csv = os.environ.get("SNEFY_VAL_CSV")
        if not val_csv:
            return
        newf = not os.path.exists(val_csv)
        with open(val_csv, "a") as vfh:
            if newf:
                vfh.write("step,id_nll,ood_nll,balanced_nll\n")
            vfh.write("{},{},{},{}\n".format(
                epoch, float(id_nll), float(ood_nll), float(balanced_nll)))


    def _eval_step_nll(self, x_support, y_support, x_query, y_query, mll):
        """Condition the GP on the support set and return the combined query NLL (float)."""
        ## Update the GP's support data.
        z_support = self.backbone(x_support).detach()
        self.base_gp_model.train()
        self.base_gp_model.set_train_data(inputs = z_support, targets = y_support, strict = False)
        self.base_gp_model.eval()

        ## Query latents and combined NLL.
        z_query = self.backbone(x_query).detach()
        nll_g = - mll(self.base_gp_model(z_query), y_query)
        nll_s = self.square_net.compute_NLL(feature = z_query, label = y_query)
        return (nll_g + nll_s).item()


    def validate(self, epoch):
        # Use a lighter eval budget during periodic validation (if configured),
        # so monitoring does not dominate training time.
        orig_iter_test = self.config.iter_test
        vit = getattr(self.config, "valid_iter_test", 0)
        if vit and vit > 0:
            self.config.iter_test = vit

        if self.config.dataset_name in ['sines', 'mixed_noise_sines', 'NDX100', 'EEG', 'Power']:
            # Train on in-distribution data only; evaluate on both in- and out-of-distribution.
            cur_id_nll = self.evaluate(require_results = True)
            self._track_best("best_id_nll", "best_id_epoch", cur_id_nll, epoch, "_best_id")

            self.config.in_range = False
            cur_ood_nll = self.evaluate(require_results = True)
            self._track_best("best_ood_nll", "best_ood_epoch", cur_ood_nll, epoch, "_best_ood")
            self.config.in_range = True

            cur_balanced_nll = cur_id_nll + cur_ood_nll
            self._track_best("best_balanced_nll", "best_balanced_epoch", cur_balanced_nll, epoch, "_best_balanced")

            wandb_log(self.config,
                      {"val/id_nll": cur_id_nll,
                       "val/ood_nll": cur_ood_nll,
                       "val/balanced_nll": cur_balanced_nll},
                      step = epoch)
            self._append_val_curve(epoch, cur_id_nll, cur_ood_nll, cur_balanced_nll)

        elif self.config.dataset_name in ['QMUL']:
            # In- and out-of-distribution QMUL experiments are independent.
            cur_nll = self.evaluate(require_results = True)
            self._track_best("best_nll", "best_epoch", cur_nll, epoch, "_best")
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

        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.base_likelihood, self.base_gp_model)

        nll_list = list()
        pbar = tqdm(range(self.config.iter_test), mininterval = 1)
        pbar.set_description("SNEFY Process - Evaluation ({})".format("In-Range" if self.config.in_range
                                                                      else "Out-of-Range"))

        for epoch in pbar:
            x_support, y_support, x_query, y_query = test_data_loader.sample_data()
            nll_list.append(self._eval_step_nll(x_support, y_support, x_query, y_query, mll))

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
        gp_state_dict         = self.base_gp_model.state_dict()
        likelihood_state_dict = self.base_likelihood.state_dict()
        nn_state_dict         = self.backbone.state_dict()
        square_dict           = self.square_net.state_dict()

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

        self.base_gp_model.load_state_dict(ckpt['gp'])
        self.base_likelihood.load_state_dict(ckpt['likelihood'])
        self.backbone.load_state_dict(ckpt['net'])
        self.square_net.load_state_dict(ckpt['square'])
