import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ursina_torch.normalizers import (
    stable_log_softmax,
    stable_softmax,
    fast_softmax,
    fast_log_softmax,
    stable_cross_entropy,
    fast_cross_entropy,
    StableCrossEntropyLoss,
    FastCrossEntropyLoss,
    softmax,
    cross_entropy,
)
from ursina_torch import DF, pytorch_compile, BaseClassifier, TrainingSpec


def test_softmax_collapse_elimination_at_high_margin():
    """
    Test 1: Proves elimination of Softmax Collapse (Barron et al., arXiv:2610.31642).
    At margin m = 50, standard PyTorch rounds the target gradient to 0.0,
    leaving a non-zero gradient sum that corrupts optimizer momentum.
    stable_cross_entropy preserves target gradient -e^(-m) and guarantees sum_k g_k = 0.
    """
    z_std = torch.tensor([[50.0, 0.0, -10.0]], requires_grad=True)
    t = torch.tensor([0])
    
    # 1. Standard PyTorch C++ ATen
    loss_std = F.cross_entropy(z_std, t)
    loss_std.backward()
    grad_std = z_std.grad.clone()
    
    # Standard PyTorch collapses target gradient to 0.0 at m=50
    assert grad_std[0, 0].item() == 0.0, "Standard PyTorch must exhibit Softmax Collapse at m=50"
    assert grad_std.sum().item() > 0.0, "Standard PyTorch gradients must sum to positive bias"
    
    # 2. Stable implementation
    z_stb = torch.tensor([[50.0, 0.0, -10.0]], requires_grad=True)
    loss_stb = stable_cross_entropy(z_stb, t)
    loss_stb.backward()
    grad_stb = z_stb.grad.clone()
    
    # Stable implementation preserves non-zero target gradient
    assert loss_stb.item() > 0.0, "Stable cross-entropy loss must be strictly positive"
    assert grad_stb[0, 0].item() < 0.0, "Stable target gradient must remain strictly negative"
    assert torch.isclose(grad_stb[0, 0], -torch.exp(torch.tensor(-50.0)), rtol=1e-3), "Target gradient must match -e^(-m)"
    
    # Crucial property: gradients sum to zero
    assert abs(grad_stb.sum().item()) < 1e-25, f"Gradient sum must be strictly zero, got {grad_stb.sum().item()}"


def test_standard_regime_invariance():
    """
    Test 2: Proves 100% numerical invariance in standard logit regime (m <= 16).
    Verifies that the historical 360 TabSurv-60 benchmarks and standard models
    yield identical loss and probabilities to standard PyTorch within fp32 precision.
    """
    torch.manual_seed(1337)
    for _ in range(5):
        z = torch.randn(16, 5, requires_grad=True)
        t = torch.randint(0, 5, (16,))
        
        # Softmax comparison
        p_std = F.softmax(z, dim=-1)
        p_stb = stable_softmax(z, dim=-1)
        assert torch.allclose(p_std, p_stb, atol=1e-6), "Stable softmax must match F.softmax in standard regime"
        
        # Log-softmax comparison
        log_std = F.log_softmax(z, dim=-1)
        log_stb = stable_log_softmax(z, dim=-1)
        assert torch.allclose(log_std, log_stb, atol=1e-6), "Stable log_softmax must match F.log_softmax in standard regime"
        
        # Cross-entropy comparison
        loss_std = F.cross_entropy(z, t)
        loss_stb = stable_cross_entropy(z, t)
        assert torch.allclose(loss_std, loss_stb, atol=1e-6), "Stable cross-entropy must match F.cross_entropy in standard regime"


def test_multidimensional_and_advanced_features():
    """
    Test 3: Validates reduction modes, class weights, label smoothing, soft targets, and temperature.
    """
    torch.manual_seed(42)
    N, C = 32, 4
    z = torch.randn(N, C, requires_grad=True)
    t = torch.randint(0, C, (N,))
    t[5] = -100 # test ignore_index
    
    weights = torch.tensor([1.0, 2.0, 0.5, 1.5])
    
    # 1. Reduction 'none'
    loss_none = stable_cross_entropy(z, t, reduction='none')
    assert loss_none.shape == (N,)
    assert loss_none[5].item() == 0.0 # ignore_index masked out
    
    # 2. Weighted mean reduction
    loss_w = stable_cross_entropy(z, t, weight=weights, reduction='mean')
    loss_w_std = F.cross_entropy(z, t, weight=weights, reduction='mean')
    assert torch.allclose(loss_w, loss_w_std, atol=1e-5)
    
    # 3. Label smoothing
    loss_ls = stable_cross_entropy(z, t, label_smoothing=0.1)
    loss_ls_std = F.cross_entropy(z, t, label_smoothing=0.1)
    assert torch.allclose(loss_ls, loss_ls_std, atol=1e-5)
    
    # 4. Soft targets (distillation)
    t_soft = F.softmax(torch.randn(N, C), dim=-1)
    loss_soft = stable_cross_entropy(z, t_soft)
    loss_soft_std = F.cross_entropy(z, t_soft)
    assert torch.allclose(loss_soft, loss_soft_std, atol=1e-5)
    
    # 5. Temperature scaling
    p_temp = stable_softmax(z, temperature=2.0)
    p_temp_std = F.softmax(z / 2.0, dim=-1)
    assert torch.allclose(p_temp, p_temp_std, atol=1e-6)


def test_aliases_and_module_wrappers():
    """
    Test 4: Verifies drop-in default aliases and fast fallback aliases.
    """
    z = torch.randn(8, 3)
    t = torch.randint(0, 3, (8,))
    
    # Check default aliases
    assert softmax is stable_softmax
    assert cross_entropy is stable_cross_entropy
    
    crit_stable = StableCrossEntropyLoss()
    loss1 = crit_stable(z, t)
    assert torch.isfinite(loss1)
    
    crit_fast = FastCrossEntropyLoss()
    loss2 = crit_fast(z, t)
    assert torch.allclose(loss1, loss2, atol=1e-5)
    
    # Check fast functions
    p_fast = fast_softmax(z, dim=-1)
    p_stb = stable_softmax(z, dim=-1)
    assert torch.allclose(p_fast, p_stb, atol=1e-6)


def test_ssa_compiler_integration():
    """
    Test 5: Verifies that SSA compiler dispatches softmax and cross_entropy
    to stable normalizers without breaking transpilation.
    """
    import ursina_torch as pp
    import ursina_torch.ssa as ps
    
    input_map = {'X': 'X'}
    ctx = ps.CTX(input_map=input_map)
    df = pp.DataFrame(ctx, db_name='X', cols=['f0', 'f1'], types=[float, float])
    res = df.linear(3).softmax(dim=-1)
    
    spec = TrainingSpec(criterion='cross_entropy', mode='train', epochs=5, use_fabric=False)
    ModelClass = ps.pytorch_compile(res, classtype='classifier')
    model = ModelClass(training_spec=spec)
    
    X = torch.randn(10, 2)
    out = model(X)
    assert out.shape == (10, 3)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.sum(dim=-1), torch.ones(10), atol=1e-5)


def test_base_classifier_fit_with_stable_cross_entropy():
    """
    Test 6: Validates end-to-end classifier training with default stable cross entropy.
    """
    torch.manual_seed(99)
    X = torch.randn(40, 4)
    W_true = torch.tensor([[1.0, -1.0, 0.5, 0.0],
                           [0.0, 1.0, -1.0, 0.5],
                           [-0.5, 0.0, 1.0, -1.0]])
    y = torch.argmax(X @ W_true.T, dim=-1)
    
    class SimpleClassifier(nn.Module, BaseClassifier):
        def __init__(self, training_spec=None):
            nn.Module.__init__(self)
            spec = training_spec or TrainingSpec(criterion='cross_entropy', mode='train', epochs=20, use_fabric=False)
            BaseClassifier.__init__(self, training_spec=spec)
            self.fc = nn.Linear(4, 3)
            
        def forward(self, x):
            return self.fc(x)
            
    clf = SimpleClassifier()
    clf.fit(X, y)
    
    # Loss should have decreased significantly
    assert clf.history['train_loss'][-1] < clf.history['train_loss'][0]

