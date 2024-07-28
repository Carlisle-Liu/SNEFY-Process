import torch
import numpy as np
from model.kernel import snake_kernel, snake


class SquareNet(torch.nn.Module):
    """
    Squared neural net with Gaussian base measure
    psi_fun is psi in the squared probability model.
    kernel_fun is K_{\nu'', \psi}, where \nu'' is the Gaussian measure
    """
    def __init__(self, config):
        super().__init__()
        self.a = torch.nn.Parameter(torch.Tensor([0.5]))
        #self.sigma_fun = snake
        #self.kernel_fun = snake_kernel
        self.Vmap = torch.nn.Linear(config.SN_dim_latent, config.SN_dim_out, bias=False)
        torch.nn.init.normal_(self.Vmap.weight, 0, np.sqrt(1.0 / config.SN_dim_latent))
        self.Wmap = torch.nn.Linear(config.data_dim, config.SN_dim_latent, bias=True)
        torch.nn.init.normal_(self.Wmap.weight, 0, 1.)
        self.Wmap.bias = torch.nn.Parameter(torch.ones_like(self.Wmap.bias))
        self.noise_var = torch.tensor(config.Noise_Var)
        self.mode = config.mode
        self.device = config.device

    def sigma_fun(self, z):
        return snake(z, self.a)

    def kernel_fun(self, W1, W2, B1, B2):
        return snake_kernel(W1, W2, B1, B2, self.a)

    def set_nu_ddash(self, nu_dd):
        self.nu_ddash = nu_dd
        self.mean = self.nu_ddash.mean
        self.covar_mat = self.nu_ddash.covariance_matrix
    
    def _forward_numerator(self, f, gamma_star):
        gamma_inv_f = torch.linalg.lstsq(gamma_star, f).solution
        net_out = self.Vmap(self.sigma_fun(self.Wmap(gamma_inv_f.T)))
        return torch.linalg.norm(net_out, dim = 1) ** 2

    def _forward_denominator(self, gamma_star):
        M = self.Vmap.weight.T @ self.Vmap.weight
        W_gamma_inv = self.Wmap.weight @ torch.linalg.pinv(gamma_star)

        # Cholesky fails, but eigendecomp works (some eigenvalues are numerically negative).
        # WA = W_gamma_inv @ torch.linalg.cholesky(self.covar_mat) + 1e-6 * torch.eye(self.covar_mat.shape[0])
        eig = torch.linalg.eigh(self.covar_mat)
        fac = eig[1] @ torch.sqrt(torch.diag(torch.clip(eig[0], 0, None)))

        # WA = self.Wmap.weight @ torch.linalg.lstsq(gamma_star, fac).solution
        WA = W_gamma_inv @ fac
        Wmpb = self.Wmap.bias + W_gamma_inv @ self.mean
        K = self.kernel_fun(WA, WA, Wmpb[:, None], Wmpb[:, None])

        return torch.sum(M * K)

    def forward(self, f, gamma_star):
        num = self._forward_numerator(f, gamma_star)
        denom = self._forward_denominator(gamma_star)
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

        # Cholesky fails, but eigendecomp works (some eigenvalues are numerically negative)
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
        temp = torch.eye(gamma_X.shape[0]).to(self.device)
        temp1 = torch.eye(gamma_X.shape[1]).to(self.device)

        mean = gamma_X.T @ torch.linalg.solve(gamma_X @ gamma_X.T + noise_var * temp, Y)
        covar = temp1 - gamma_X.T @ torch.linalg.solve(gamma_X @ gamma_X.T + noise_var * temp, gamma_X)

        M = self.Vmap.weight.T @ self.Vmap.weight
        W = self.Wmap.weight 
        b = self.Wmap.bias

        if self.mode == 'train':
            decomp = torch.linalg.cholesky(covar)
            WA = W @ decomp
            bias = b + W @ mean
        elif self.mode == 'eval':
            eig = torch.linalg.eigh(covar)
            fac = eig[1] @ torch.sqrt(torch.diag(torch.clip(eig[0], 0, None)))
            WA = W @ fac
            bias = b + W @ mean

        K = self.kernel_fun(WA, WA, bias[:, None], bias[:, None])
        return torch.sum(M * K)

    def compute_NLL(self, feature, label):
        n = feature.shape[0]
        # Introduce a small noise variance for numerical stability during training.
        if self.mode == 'train':
            numer = self.tr_K_M_nu(gamma_X = feature, 
                                   Y = label, 
                                   noise_var = self.noise_var)
        elif self.mode == 'eval':
            numer = self.tr_K_M_nu(gamma_X = feature, 
                                   Y = label, 
                                   noise_var = torch.tensor(0.0))
        denom = self.tr_K_M_mu()
        NLL = - (torch.log(numer) - torch.log(denom)) / n
        return NLL
    



