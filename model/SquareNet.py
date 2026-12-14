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
        self.Vmap = torch.nn.Linear(config.SN_dim_latent, config.SN_dim_out, bias=False)
        torch.nn.init.normal_(self.Vmap.weight, 0, np.sqrt(1.0 / config.SN_dim_latent))
        self.Wmap = torch.nn.Linear(config.data_dim, config.SN_dim_latent, bias=True)
        torch.nn.init.normal_(self.Wmap.weight, 0, 1.)
        self.Wmap.bias = torch.nn.Parameter(torch.ones_like(self.Wmap.bias))
        self.mode = config.mode
        self.device = config.device

        # --- numerical-stability / ablation knobs (defaults reproduce the original behaviour) ---
        self._train_noise_var = float(config.SN_noise_var)
        self.eval_noise_var   = float(getattr(config, "sn_eval_noise_var", 0.0))
        self.train_decomp     = getattr(config, "sn_train_decomp", "cholesky")
        self.eval_decomp      = getattr(config, "sn_eval_decomp", "eigh")
        self.train_solve      = getattr(config, "sn_train_solve", "solve")
        self.eval_solve       = getattr(config, "sn_eval_solve", "lstsq")
        self.learnable_noise  = bool(getattr(config, "sn_learnable_noise", False))
        self.noise_floor      = float(getattr(config, "sn_noise_floor", 1e-4))
        # Eval-only: if a single eval's NLL comes out non-finite (or the solve/decomp
        # throws), retry just that eval with escalating jitter added to the eval noise,
        # gpytorch-style. Default off -> behaviour is unchanged. Healthy evals use the
        # first attempt (extra = 0.0), so their NLL is bit-identical to eval_noise_var.
        self.eval_jitter_fallback = bool(getattr(config, "sn_eval_jitter_fallback", False))
        self.jitter_schedule      = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]

        if self.learnable_noise:
            # noise = floor + softplus(raw); initialise raw so noise ~= SN_noise_var.
            target = max(self._train_noise_var - self.noise_floor, 1e-8)
            raw0 = float(np.log(np.expm1(target)))  # inverse softplus
            self.noise_raw = torch.nn.Parameter(torch.tensor(raw0))
        else:
            # Plain (non-parameter) attribute, as in the original, so the state_dict is unchanged.
            self.noise_var = torch.tensor(self._train_noise_var)

    def _train_noise(self):
        if self.learnable_noise:
            return self.noise_floor + torch.nn.functional.softplus(self.noise_raw)
        return self.noise_var

    def _solve(self, A, B):
        method = self.train_solve if self.mode == 'train' else self.eval_solve
        if method == "lstsq":
            return torch.linalg.lstsq(A, B).solution
        elif method == "pinv":
            return torch.linalg.pinv(A) @ B
        return torch.linalg.solve(A, B)

    def _decompose(self, covar, method):
        if method == "cholesky":
            return torch.linalg.cholesky(covar)
        elif method == "cholesky_jitter":
            eps = 1e-6
            I = torch.eye(covar.shape[0], device=covar.device, dtype=covar.dtype)
            return torch.linalg.cholesky(covar + eps * I)
        elif method == "eigh":
            eig = torch.linalg.eigh(covar)
            return eig[1] @ torch.sqrt(torch.diag(torch.clip(eig[0], 0, None)))
        raise ValueError("Unknown decomposition method: {}".format(method))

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

        A = gamma_X @ gamma_X.T + noise_var * temp
        mean = gamma_X.T @ self._solve(A, Y)
        covar = temp1 - gamma_X.T @ self._solve(A, gamma_X)

        M = self.Vmap.weight.T @ self.Vmap.weight
        W = self.Wmap.weight
        b = self.Wmap.bias

        # Decomposition of the covariance: cholesky in train, eigh (tolerates
        # numerically-negative eigenvalues) in eval, by default.
        decomp_method = self.train_decomp if self.mode == 'train' else self.eval_decomp
        decomp = self._decompose(covar, decomp_method)
        WA = W @ decomp
        bias = b + W @ mean

        K = self.kernel_fun(WA, WA, bias[:, None], bias[:, None])
        return torch.sum(M * K)

    def _nll_once(self, feature, label, noise_var):
        n = feature.shape[0]
        numer = self.tr_K_M_nu(gamma_X = feature, Y = label, noise_var = noise_var)
        denom = self.tr_K_M_mu()
        return - (torch.log(numer) - torch.log(denom)) / n

    def compute_NLL(self, feature, label):
        # Train uses --SN_noise_var jitter for numerical stability; eval uses
        # --sn_eval_noise_var (0.0 by default, matching the original behaviour).
        if self.mode == 'train':
            return self._nll_once(feature, label, self._train_noise())

        base = self.eval_noise_var
        if not self.eval_jitter_fallback:
            # Original behaviour: one attempt; may be non-finite or raise.
            return self._nll_once(feature, label, base)

        # Fallback on: first attempt at the configured eval noise (extra = 0.0, so
        # healthy evals are unchanged), then escalating jitter only if non-finite / error.
        for extra in [0.0] + self.jitter_schedule:
            try:
                cand = self._nll_once(feature, label, base + extra)
            except Exception:
                continue
            if torch.isfinite(cand):
                return cand
        # Schedule exhausted: report honestly as a failure rather than hide it.
        return torch.tensor(float("nan"), device = self.device)
    



