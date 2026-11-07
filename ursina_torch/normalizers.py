# HMAC-SHA256: 226ec5db151c07bbb44057c6b871c48cdb53148a8feb810cb3e48c4505d7328e
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    import torch
    import torch.nn as nn

    def l1norm(arr):
        return arr / (torch.sum(arr, dim=-1, keepdim=True) + 1e-08)

    def l2norm(arr):
        return arr / torch.sqrt(torch.sum(arr ** 2, dim=-1, keepdim=True) + 1e-08)

    def minmaxnorm(arr):
        arr_min = torch.min(arr, dim=-1, keepdim=True)[0]
        arr_max = torch.max(arr, dim=-1, keepdim=True)[0]
        return (arr - arr_min) / (arr_max - arr_min + 1e-08)

    def stable_log_softmax(arr, temperature=1.0, dim=-1):
        """
        Numerically stable log_softmax (Barron et al., arXiv:2610.31642, Oct 2026).
        Prevents Softmax Collapse by computing logit margin m excluding the dominant logit,
        and combining them with softplus(-m) in log-space.
        Guarantees non-vanishing log-probabilities down to exponent underflow (~10^-38 in fp32)
        and exact zero-sum gradients (sum_k g_k = 0).
        """
        if temperature != 1.0:
            z = arr / temperature
        else:
            z = arr
        dim = dim % z.ndim
        K = z.shape[dim]
        if K == 1:
            return torch.zeros_like(z)
        i_max = torch.argmax(z, dim=dim, keepdim=True)
        z_max = torch.take_along_dim(z, i_max, dim=dim)
        is_max = torch.zeros_like(z, dtype=torch.bool).scatter_(dim, i_max, True)
        shifted = torch.where(is_max, torch.zeros_like(z), z - z_max)
        others = torch.where(is_max, torch.tensor(float('-inf'), device=z.device, dtype=z.dtype), shifted)
        m = -torch.logsumexp(others, dim=dim, keepdim=True)
        return shifted - torch.nn.functional.softplus(-m)

    def stable_softmax(arr, temperature=1.0, dim=-1):
        """
        Numerically stable softmax (Barron et al., arXiv:2610.31642, Oct 2026).
        Evaluated as exp(stable_log_softmax(arr, temperature=temperature, dim=dim)).
        """
        return torch.exp(stable_log_softmax(arr, temperature=temperature, dim=dim))

    def fast_softmax(arr, temperature=1.0, dim=-1):
        """Standard fast PyTorch C++ ATen softmax kernel."""
        if temperature != 1.0:
            arr = arr / temperature
        return torch.softmax(arr, dim=dim)

    def fast_log_softmax(arr, temperature=1.0, dim=-1):
        """Standard fast PyTorch C++ ATen log_softmax kernel."""
        if temperature != 1.0:
            arr = arr / temperature
        return torch.nn.functional.log_softmax(arr, dim=dim)

    def stable_cross_entropy(z, target, weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0):
        """
        Numerically stable cross-entropy loss (Barron et al., arXiv:2610.31642, Oct 2026).
        Fixes Softmax Collapse: target logit gradient remains -e^(-m)/(1 + e^(-m))
        rather than abruptly rounding to 0.0 at logit margin m > 16.6 (fp32) or m > 5.5 (bf16).
        Guarantees sum_k g_k = 0 analytically and computationally across all precisions.
        """
        if target.ndim == z.ndim and target.shape == z.shape and target.dtype.is_floating_point:
            log_p = stable_log_softmax(z, dim=-1)
            loss = -(target * log_p).sum(dim=-1)
            if weight is not None:
                w = (target * weight).sum(dim=-1)
                loss = loss * w
            if reduction == 'mean':
                return loss.mean()
            elif reduction == 'sum':
                return loss.sum()
            return loss
        t = target.long()
        if t.ndim == z.ndim and t.shape[-1] == 1:
            t = t.squeeze(-1)
        valid_mask = t != ignore_index
        t_safe = torch.where(valid_mask, t, torch.zeros_like(t))
        z_t = torch.take_along_dim(z, t_safe.unsqueeze(-1), dim=-1)
        is_t = torch.zeros_like(z, dtype=torch.bool).scatter_(-1, t_safe.unsqueeze(-1), True)
        diff = z - z_t
        others = torch.where(is_t, torch.tensor(float('-inf'), device=z.device, dtype=z.dtype), diff)
        m = -torch.logsumexp(others, dim=-1, keepdim=True)
        loss_raw = torch.nn.functional.softplus(-m).squeeze(-1)
        if label_smoothing > 0.0:
            log_p = stable_log_softmax(z, dim=-1)
            loss_smooth = -log_p.mean(dim=-1)
            loss_raw = (1.0 - label_smoothing) * loss_raw + label_smoothing * loss_smooth
        if weight is not None:
            loss_raw = loss_raw * weight[t_safe]
        loss = torch.where(valid_mask, loss_raw, torch.zeros_like(loss_raw))
        if reduction == 'mean':
            if weight is not None:
                denom = (weight[t_safe] * valid_mask.float()).sum().clamp(min=1e-08)
                return loss.sum() / denom
            else:
                denom = valid_mask.float().sum().clamp(min=1.0)
                return loss.sum() / denom
        elif reduction == 'sum':
            return loss.sum()
        else:
            return loss

    def fast_cross_entropy(z, target, weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0):
        """Standard fast PyTorch C++ ATen cross_entropy kernel."""
        return torch.nn.functional.cross_entropy(z, target, weight=weight, ignore_index=ignore_index, reduction=reduction, label_smoothing=label_smoothing)

    class StableCrossEntropyLoss(nn.Module):
        """
        Drop-in replacement for nn.CrossEntropyLoss with Barron et al. (2026) numerical fix.
        """

        def __init__(self, weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0):
            super().__init__()
            self.register_buffer('weight', weight if isinstance(weight, torch.Tensor) else torch.tensor(weight, dtype=torch.float32) if weight is not None else None)
            self.ignore_index = ignore_index
            self.reduction = reduction
            self.label_smoothing = label_smoothing

        def forward(self, input, target):
            return stable_cross_entropy(input, target, weight=self.weight, ignore_index=self.ignore_index, reduction=self.reduction, label_smoothing=self.label_smoothing)

    class FastCrossEntropyLoss(nn.CrossEntropyLoss):
        """Standard fast nn.CrossEntropyLoss."""
        pass
    softmax = stable_softmax
    log_softmax = stable_log_softmax
    cross_entropy = stable_cross_entropy
    CrossEntropyLoss = StableCrossEntropyLoss

    def lxnorm(arr, order=2.0):
        return arr / (torch.pow(torch.sum(torch.pow(arr, order), dim=-1, keepdim=True), 1.0 / order) + 1e-08)

    class Entmax15Function(torch.autograd.Function):
        """
        Exact analytical 1.5-entmax (Peters, Niculae, & Martins, ACL 2019).
        Computes Euclidean projection with Tsallis alpha=1.5 entropy onto the probability simplex:
        p = [ (x - tau) / 2 ]_+ ^ 2.
        Its analytical Jacobian is continuous everywhere (d p_i / d z_j proportional to sqrt(p_i)),
        ensuring continuous gradient flow to the boundary while outputting exact zeros.
        """

        @staticmethod
        @torch.compiler.disable(recursive=False)
        def forward(ctx, x, dim=-1):
            ctx.dim = dim
            if dim != -1 and dim != x.ndim - 1:
                x_t = x.transpose(dim, -1)
                transposed = True
            else:
                x_t = x
                transposed = False
            orig_shape = x_t.shape
            flat_x = x_t.reshape(-1, orig_shape[-1])
            d = flat_x.shape[-1]
            x_sorted, _ = torch.sort(flat_x, descending=True, dim=-1)
            cumsum_x = torch.cumsum(x_sorted, dim=-1)
            cumsum_x2 = torch.cumsum(x_sorted ** 2, dim=-1)
            rho = torch.arange(1, d + 1, device=x.device, dtype=x.dtype)
            delta_div_4 = cumsum_x ** 2 - rho * cumsum_x2 + 4.0 * rho
            delta_div_4 = torch.clamp(delta_div_4, min=0.0)
            tau_candidates = (cumsum_x - torch.sqrt(delta_div_4)) / rho
            is_support = tau_candidates <= x_sorted
            support_size = torch.sum(is_support, dim=-1, keepdim=True)
            tau = torch.gather(tau_candidates, -1, (support_size - 1).clamp(min=0))
            p = torch.clamp((flat_x - tau) / 2.0, min=0.0) ** 2
            p = p.reshape(orig_shape)
            if transposed:
                p = p.transpose(ctx.dim, -1)
            ctx.save_for_backward(p)
            return p

        @staticmethod
        def backward(ctx, grad_output):
            p, = ctx.saved_tensors
            dim = ctx.dim
            sqrt_p = torch.sqrt(p)
            sum_sqrt_p = torch.sum(sqrt_p, dim=dim, keepdim=True)
            sum_sqrt_p = torch.clamp(sum_sqrt_p, min=1e-12)
            v = grad_output * sqrt_p
            v_bar = torch.sum(v, dim=dim, keepdim=True) / sum_sqrt_p
            grad_input = sqrt_p * (grad_output - v_bar)
            return (grad_input, None)

    def entmax15(arr, dim=-1):
        """Applies fast closed-form 1.5-entmax mapping over dimension dim."""
        return Entmax15Function.apply(arr, dim)

    class EntmaxBisectFunction(torch.autograd.Function):
        """
        Arbitrary alpha-entmax with bisection search and exact analytical derivatives
        with respect to both inputs z and parameter alpha via the Implicit Function Theorem.
        """

        @staticmethod
        @torch.compiler.disable(recursive=False)
        def forward(ctx, z, alpha, dim=-1, n_iter=12):
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.tensor(float(alpha), dtype=z.dtype, device=z.device)
            ctx.dim = dim
            orig_shape = z.shape
            if dim != -1 and dim != z.ndim - 1:
                z_t = z.transpose(dim, -1)
                transposed = True
            else:
                z_t = z
                transposed = False
            flat_z = z_t.reshape(-1, orig_shape[-1])
            d = flat_z.shape[-1]
            inv_alpha_minus_1 = 1.0 / (alpha.clamp(min=1.0001) - 1.0)
            z_max = torch.max(flat_z, dim=-1, keepdim=True)[0]
            d_tensor = torch.as_tensor(d, dtype=z.dtype, device=z.device)
            tau_lo = z_max - d_tensor ** (alpha.clamp(min=1.0001, max=2.0) - 1.0) * inv_alpha_minus_1
            tau_hi = z_max
            for _ in range(n_iter):
                tau_mid = (tau_lo + tau_hi) * 0.5
                p = torch.clamp((alpha - 1.0) * (flat_z - tau_mid), min=0.0) ** inv_alpha_minus_1
                sum_p = torch.sum(p, dim=-1, keepdim=True)
                mask = sum_p > 1.0
                tau_lo = torch.where(mask, tau_mid, tau_lo)
                tau_hi = torch.where(mask, tau_hi, tau_mid)
            tau = (tau_lo + tau_hi) * 0.5
            p = torch.clamp((alpha - 1.0) * (flat_z - tau), min=0.0) ** inv_alpha_minus_1
            p = p / torch.sum(p, dim=-1, keepdim=True).clamp(min=1e-12)
            p = p.reshape(orig_shape)
            if transposed:
                p = p.transpose(dim, -1)
            ctx.save_for_backward(p, alpha)
            return p

        @staticmethod
        def backward(ctx, grad_output):
            p, alpha = ctx.saved_tensors
            dim = ctx.dim
            mask = p > 0.0
            factor = torch.where(mask, p ** (2.0 - alpha), torch.zeros_like(p))
            sum_factor = torch.sum(factor, dim=dim, keepdim=True).clamp(min=1e-12)
            v = grad_output * factor
            v_bar = torch.sum(v, dim=dim, keepdim=True) / sum_factor
            grad_z = factor * (grad_output - v_bar)
            a_minus_1 = (alpha - 1.0).clamp(min=1e-06)
            log_p = torch.where(mask, torch.log(p.clamp(min=1e-20)), torch.zeros_like(p))
            u = torch.where(mask, p * (1.0 - a_minus_1 * log_p) / a_minus_1 ** 2, torch.zeros_like(p))
            sum_u = torch.sum(u, dim=dim, keepdim=True)
            dp_dalpha = u - factor * (sum_u / sum_factor)
            grad_alpha = torch.sum(grad_output * dp_dalpha)
            return (grad_z, grad_alpha, None, None)

    def entmax_bisect(z, alpha=1.5, dim=-1, n_iter=12):
        """Computes entmax for arbitrary alpha in (1.0, 2.0] via bisection root-finding."""
        if not isinstance(alpha, torch.Tensor):
            alpha = torch.tensor(float(alpha), dtype=z.dtype, device=z.device)
        return EntmaxBisectFunction.apply(z, alpha, dim, n_iter)

    class ElasticEntmax(nn.Module):
        """
        Trainable entmax gate with ElasticNet regularization anchored at alpha = 2.0 (Sparsemax).
        Dynamically discovers the optimal sparsity per node during end-to-end training.
        
        alpha = 1.0 + sigmoid(theta)  --> constrained in (1.0, 2.0)
        Penalty: gamma * [ l1 * (2 - alpha) + l2 * (2 - alpha)^2 ]
        """

        def __init__(self, init_alpha=1.5, gamma=0.01, l1=0.5, l2=0.5):
            super().__init__()
            prob = init_alpha - 1.0
            prob = max(0.0001, min(1.0 - 0.0001, prob))
            init_theta = torch.log(torch.tensor(prob / (1.0 - prob), dtype=torch.float32))
            self.theta = nn.Parameter(init_theta)
            self.gamma = gamma
            self.l1 = l1
            self.l2 = l2

        @property
        def alpha(self):
            return 1.0 + torch.sigmoid(self.theta)

        def forward(self, z, dim=-1):
            return EntmaxBisectFunction.apply(z, self.alpha, dim, 12)

        def penalty(self):
            """ElasticNet penalty anchored at 2.0 (Sparsemax)."""
            dist = 2.0 - self.alpha
            return self.gamma * (self.l1 * dist + self.l2 * dist ** 2)

    def entmax(z, dim=-1, alpha=None):
        """
        Unified entmax dispatcher:
        - If alpha is None: defaults to fast closed-form 1.5-entmax.
        - If alpha is given: evaluates general alpha-entmax via bisection.
        """
        if alpha is None:
            return entmax15(z, dim=dim)
        return entmax_bisect(z, alpha=alpha, dim=dim)
finally:
    system.watchdog.stop()
    system.exit_sandbox()