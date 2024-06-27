import gpytorch
import torch
import numpy as np
from linear_operator.operators import LowRankRootLinearOperator, DiagLinearOperator
from linear_operator import to_linear_operator, to_dense

from data.qmul_loader import get_batch, train_people, test_people

import torch.nn as nn
import pdb
from configs import kernel_type




class FiniteFeatureKernel(gpytorch.kernels.Kernel):
    def __init__(self, feature_extractor):
        super().__init__()
        self.feature_extractor = feature_extractor

    def __call__(self, x1, x2=None):
        # f1 = self.feature_extractor(x1)
        f1 = x1
        f1 = f1/np.sqrt(f1.shape[1])*1.5
        if x2 is None:
            return LowRankRootLinearOperator(f1)
        else:
            # f2 = self.feature_extractor(x2)
            f2 = x2
            f2 = f2/np.sqrt(f2.shape[1])*1.5
            return to_linear_operator(f1) @ to_linear_operator(f2).T
        """
        if x2 is None:
            return f1 @ f1.T
        else:
            f2 = self.feature_extractor(x2)/10
        return f1 @ f2.T
        """


class ExactGPLayer(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, kernel='linear'):
        super(ExactGPLayer, self).__init__(train_x, train_y, likelihood)
        self.mean_module  = gpytorch.means.ConstantMean()

        ## RBF kernel
        if(kernel=='rbf' or kernel=='RBF'):
            self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
        ## Spectral kernel
        elif(kernel=='spectral'):
            self.covar_module = gpytorch.kernels.SpectralMixtureKernel(num_mixtures=4, ard_num_dims=2916)
        else:
            raise ValueError("[ERROR] the kernel '" + str(kernel) + "' is not supported for regression, use 'rbf' or 'spectral'.")

    def forward(self, x):
        mean_x  = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, feature_extractor):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        #self.mean_module = gpytorch.means.ConstantMean()
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = FiniteFeatureKernel(feature_extractor)
        #self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

    def _log_prob_marginal_prior_or_posterior(self, f, x, mode='prior'):
        """
        Return the log of the posterior predictive density evaluated at f
        evaluated at x, for every combination of f and x. x is of size n, 
        and f is of size m. The result is an array of size (m,n)
        """
        all_preds = torch.zeros(f.shape[0], x.shape[0])

        if mode == 'prior':
            pred_mvn = self.forward(x) # Prior
        elif mode == 'posterior':
            pred_mvn = self(x) # Posterior

        var = pred_mvn.variance.reshape((-1,))
        #var = torch.clip(var, 1e-3, None)
        mean = pred_mvn.mean.reshape((-1,))

        log_prob = lambda fi: -1/2*torch.log(var*2*np.pi) - \
                1/2*((fi - mean)**2/var)

        for i, val in enumerate(f):
            preds = log_prob(torch.ones(x.shape[0])*val)
            all_preds[i,:] = preds

        return all_preds

    def log_prob_marginal_posterior(self, f, x):
        return self._log_prob_marginal_prior_or_posterior(f, x, 'posterior')

    def log_prob_marginal_prior(self, f, x):
        return self._log_prob_marginal_prior_or_posterior(f, x, 'prior')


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
        self.Vmap = torch.nn.Linear(n, m, bias=False).cuda()
        torch.nn.init.normal_(self.Vmap.weight, 0, np.sqrt(1.0/n))
        #torch.nn.init.normal_(self.Vmap.weight, 0, 1.0)
        self.Wmap = torch.nn.Linear(d, n, bias=True).cuda()
        #torch.nn.init.normal_(self.Wmap.weight, 0, np.sqrt(1.0/d))
        torch.nn.init.normal_(self.Wmap.weight, 0, 1.)
        #self.Wmap.weight = torch.nn.Parameter(0.00*self.Wmap.weight)
        self.Wmap.bias = \
                torch.nn.Parameter(torch.nn.Parameter(\
                torch.ones_like(self.Wmap.bias)))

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
        # return self._forward_numerator(f, gamma_star)
        num = self._forward_numerator(f, gamma_star)
        denom = self._forward_denominator(gamma_star)
        return num / denom

        
    def forward_marginal(self, f, gamma_star, marginal_dim=0):
        M = self.Vmap.weight.T @ self.Vmap.weight
        W_gamma_inv = self.Wmap.weight @ torch.linalg.pinv(gamma_star)

        # Keep the column corresponding to the marginal distribution aside
        W_gamma_inv_marg = W_gamma_inv[:, marginal_dim]
        W_gamma_inv = \
                torch.hstack((W_gamma_inv[:,:marginal_dim],
                    W_gamma_inv[:,marginal_dim+1:]))

        covar_mat = \
                torch.hstack((self.covar_mat[:,:marginal_dim],
                    self.covar_mat[:,marginal_dim+1:]))
        covar_mat = \
                torch.vstack((covar_mat[:marginal_dim,:],
                    covar_mat[marginal_dim+1:,:]))
        mean = torch.cat((self.mean[:marginal_dim],
            self.mean[marginal_dim+1:]))

        # Cholesky fails, but eigendecomp works (some eigenvalues are
        # numerically negative)
        # eig = torch.linalg.eigh(covar_mat)
        # fac = eig[1] @ torch.sqrt(torch.diag(torch.clip(eig[0], 0, None)))

        WA = W_gamma_inv @ torch.linalg.cholesky(covar_mat + 1e-6*torch.eye(covar_mat.shape[0]))
        # WA = W_gamma_inv @ fac

        # Remmber to add the marginal back in to the bias
        Wmpb = self.Wmap.bias + W_gamma_inv @ mean + W_gamma_inv_marg * f[marginal_dim]
        
        K = self.kernel_fun(WA, WA, Wmpb[:,None], Wmpb[:,None])

        return torch.sum(K*M) / self._forward_denominator(gamma_star)

    def tr_K_M_mu(self):
        M = self.Vmap.weight.T @ self.Vmap.weight
        W = self.Wmap.weight
        b = self.Wmap.bias

        K = self.kernel_fun(W, W, b[:,None], b[:,None])
        return torch.sum(M * K)

    def tr_K_M_nu(self, gamma_X, Y, noise_var):
        temp = torch.eye(gamma_X.shape[0]).cuda()
        temp1 = torch.eye(gamma_X.shape[1]).cuda()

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
        eig = torch.linalg.eigh(covar)
        fac = eig[1] @ torch.sqrt(torch.diag(torch.clip(eig[0], 0, None))).cuda()
        WA = W @ fac

        ## Hack the Cholesky with a slight diagonal term.
        # covar = covar + 1e-6
        # decomp = torch.linalg.cholesky(covar).cuda()
        # WA = W @ decomp
        
        bias = b + W @ mean

        K = self.kernel_fun(WA, WA, bias[:,None], bias[:,None])
        return torch.sum(M*K)


class ExactSPModel(torch.nn.Module):
    """
    Exact SNEFY process model, with Gaussian likelihood and SNEFY parameter
    prior.
    """
    def __init__(self, feature_extractor, sigma_fun, kernel_fun, n, m, d, train_x=None, train_y=None, likelihood=None):
        super().__init__()
        # self.gp_model = ExactGPModel(train_x, train_y, likelihood,
        #         feature_extractor)
        self.feature_extractor = feature_extractor.cuda()
        self.squared_net = SquaredNet(sigma_fun, kernel_fun, n, m, d).cuda()
        self.get_model_likelihood_mll(feature_extractor=feature_extractor)

    def get_model_likelihood_mll(self, feature_extractor, train_x=None, train_y=None):
        if(train_x is None): train_x=torch.ones(19, 2916).cuda()
        if(train_y is None): train_y=torch.ones(19).cuda()

        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        model = ExactGPLayer(train_x=train_x, train_y=train_y, likelihood=likelihood, kernel=kernel_type)

        self.gp_model      = model.cuda()
        self.likelihood    = likelihood.cuda()
        self.mll        = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.gp_model).cuda()
        self.mse        = nn.MSELoss()

        return self.gp_model, self.likelihood

    def _log_prob_marginal_prior_or_posterior(self, f, x, mode='prior'):
        """
        Return the log of the posterior predictive density evaluated at f
        evaluated at x, for every combination of f and x. x is of size n, 
        and f is of size m. The result is an array of size (m,n)
        """
        self.gp_model.eval()
        all_preds = torch.zeros(f.shape[0], x.shape[0])
        
        # Do the GP part of the prediction
        if mode == 'prior':
            pred_mvn = self.gp_model.forward(x) # Prior
        elif mode == 'posterior':
            pred_mvn = self.gp_model(x) # Posterior

        # pdb.set_trace()

        var = pred_mvn.variance.reshape((-1,))
        mean = pred_mvn.mean.reshape((-1,))
        log_prob = lambda fi: -1/2*torch.log(var*2*np.pi) - \
                1/2*((fi - mean)**2/var)

        # Do the squared neural net part of the prediction
        gamma_star = self.feature_extractor(x)
        self.squared_net.set_nu_ddash(pred_mvn)
        
        # Iterate over all values of f
        for i, val in enumerate(f):
            f_test = torch.ones(x.shape[0])*val
            preds = log_prob(f_test)
            snefy_pred = torch.zeros(f.shape[0])
            for j in range(f.shape[0]):
                squared_net_pred = self.squared_net.forward_marginal\
                        (f_test, gamma_star,j)
                snefy_pred[j] = squared_net_pred
            all_preds[i,:] = torch.log(snefy_pred) + preds
            print(i)
        
        return all_preds

    def log_prob_marginal_posterior(self, f, x):
        ret =  self._log_prob_marginal_prior_or_posterior(f, x, 'posterior')

        gamma_X = self.feature_extractor(self.gp_model.train_inputs[0]) 

        k = gamma_X.shape[0]
        cov = gamma_X @ gamma_X.T + \
                self.gp_model.likelihood.noise * torch.eye(k)
        cov_inv_Y = torch.linalg.solve(cov, self.gp_model.train_targets).\
                reshape((-1,1))
        gaussian_ll = -1/2*self.gp_model.train_targets.reshape((1,-1)) \
                @ cov_inv_Y - k/2*np.log(2.0*np.pi)-\
                1/2*torch.logdet(cov)

        return ret + gaussian_ll

    def log_prob_marginal_prior(self, f, x):
        return self._log_prob_marginal_prior_or_posterior(f, x, 'prior')

    def log_marginal_likelihood(self, X, Y, noise_var):
        # gamma_X = self.feature_extractor(X.reshape((-1,1))) #reshape to 2d array
        gamma_X = self.feature_extractor(X) #reshape to 2d array

        k = gamma_X.shape[0]

        temp = noise_var * torch.eye(k).cuda()

        cov = gamma_X @ gamma_X.T + temp

        

        cov_inv_Y = torch.linalg.solve(cov.cpu(), Y.cpu()).reshape((-1,1))

        print(cov_inv_Y)

        cov_inv_Y = cov_inv_Y.cuda()

        gaussian_ll = -1/2*Y.reshape((1,-1)) @ cov_inv_Y - k/2*np.log(2.0*np.pi)-\
                1/2*torch.logdet(cov)

        ll1 = torch.log(self.squared_net.tr_K_M_nu(gamma_X, Y, noise_var))-\
                torch.log(self.squared_net.tr_K_M_mu()) 
        res = ll1 + gaussian_ll

        # print(ll1.item(), gaussian_ll.item())

        # pdb.set_trace()

        #print(ll1)
        #print(gaussian_ll)

        return res / k # Note: GPyTorch mll divides by the dataset size too
    
    def log_snefy_marginal_likelihood(self, z, Y, noise_var):
        ll1 = torch.log(self.squared_net.tr_K_M_nu(z, Y, noise_var)) - torch.log(self.squared_net.tr_K_M_mu()) 
        return - ll1 / z.shape[0]

    # def set_forward(self, x, is_feature=False):
    #     pass

    # def set_forward_loss(self, x):
    #     pass

    def predictive_mean(self, x_test, base_pred, h=None, num_samples=100):
        if h is None:
            h = torch.nn.Identity()
        samples = base_pred.rsample(torch.Size([num_samples]))
        # samples = base_pred.mean.unsqueeze(0)
        self.squared_net.set_nu_ddash(base_pred)
        # final_pred = self.squared_net(samples.T, x_test).reshape((-1, 1)) * h(samples)
        final_pred = self.squared_net(samples.T, x_test).reshape((-1, 1)) * h(samples)
        return (torch.sum(final_pred, dim=0) / num_samples).reshape((-1,))
        



    def train_loop(self, epoch, optimizer):
        batch, batch_labels = get_batch(train_people)
        batch, batch_labels = batch.cuda(), batch_labels.cuda()
        for inputs, labels in zip(batch, batch_labels):
            optimizer.zero_grad()
            # z = self.feature_extractor(inputs)

            # self.gp_model.set_train_data(inputs=z, targets=labels)

            # predictions = self.gp_model(z)

            # z = self.feature_extractor(inputs)
            # self.gp_model.set_train_data(inputs=z, targets=labels)
            # predictions = self.gp_model(z)

            z = self.feature_extractor(inputs)

            self.gp_model.set_train_data(inputs=z, targets=labels)

            predictions = self.gp_model(z)
            loss_G = - self.mll(predictions, self.gp_model.train_targets)

            loss_snefy = self.log_snefy_marginal_likelihood(z, labels, noise_var=torch.tensor(0.05).cuda())

            loss = loss_G - loss_snefy

            loss.backward()
            optimizer.step()
            # mse = self.mse(predictions.mean, labels)
            mse = self.mse(predictions.mean, labels)

        return loss.item(), mse.item(), self.gp_model.likelihood.noise.item()
        # return loss.item(), loss.item(), loss.item()

    def test_loop(self, n_support, optimizer=None): # no optimizer needed for GP
        inputs, targets = get_batch(test_people)

        support_ind = list(np.random.choice(list(range(19)), replace=False, size=n_support))
        query_ind   = [i for i in range(19) if i not in support_ind]

        x_all = inputs.cuda()
        y_all = targets.cuda()

        x_support = inputs[:,support_ind,:,:,:].cuda()
        y_support = targets[:,support_ind].cuda()
        x_query   = inputs[:,query_ind,:,:,:]
        y_query   = targets[:,query_ind].cuda()

        # choose a random test person
        n = np.random.randint(0, len(test_people)-1)


        z_support = self.feature_extractor(x_support[n]).detach()
        self.gp_model.set_train_data(inputs=z_support, targets=y_support[n], strict=False)

        self.gp_model.eval()
        self.feature_extractor.eval()
        self.likelihood.eval()

        with torch.no_grad():
            z_query = self.feature_extractor(x_all[n]).detach()
            base_pred = self.gp_model(z_query)
            pred = self.predictive_mean(z_query, base_pred=base_pred)

            # nll_g = - self.mll(base_pred, y_all[n])
            # nll_s = self.log_snefy_marginal_likelihood(z_query, y_all[n], noise_var=torch.tensor(0.0).cuda())
            # nll = nll_g - nll_s

        with torch.no_grad():
            z_query = self.feature_extractor(x_all[n].detach())
            pred = self.likelihood(self.gp_model(z_query))
            pred = pred.mean

            nll = - self.mll(base_pred, y_all[n])

        mse = self.mse(pred, y_all[n])

        # pdb.set_trace()

        return mse, nll

    def save_checkpoint(self, checkpoint):
        # save state
        gp_state_dict         = self.gp_model.state_dict()
        likelihood_state_dict = self.likelihood.state_dict()
        nn_state_dict         = self.feature_extractor.state_dict()
        square_dict           = self.squared_net.state_dict()
        torch.save({'gp': gp_state_dict, 'likelihood': likelihood_state_dict, 
                    'net': nn_state_dict, 'square': square_dict}, checkpoint)

    def load_checkpoint(self, checkpoint):
        ckpt = torch.load(checkpoint)
        self.gp_model.load_state_dict(ckpt['gp'])
        self.likelihood.load_state_dict(ckpt['likelihood'])
        self.feature_extractor.load_state_dict(ckpt['net'])
        self.squared_net.load_state_dict(ckpt['square'])