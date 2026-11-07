import torch
import torch.optim as optim
from ursina_torch.normalizers import entmax15

def test_rule6_prototype_routing_entmax():
    """
    Rule 6: Relational Prototype Routing (Soft-GAT / MoE) -> 1.5-entmax.
    Verifies that:
    1. Each instance routes exclusively to a compact active subset of prototypes (exact zeros).
    2. Over multi-step optimization, inactive prototypes smoothly resuscitate without freezing
       (confirming that the continuous sqrt(p) Jacobian eliminates dead-prototype starvation).
    """
    torch.manual_seed(42)
    n_instances = 30
    n_prototypes = 16
    in_dim = 16

    x = torch.randn(n_instances, in_dim)
    prototypes = torch.randn(n_prototypes, in_dim, requires_grad=True)
    w_attn = torch.randn(in_dim, n_prototypes, requires_grad=True)

    optimizer = optim.Adam([prototypes, w_attn], lr=0.05)

    # 1. Forward step: check exact sparsity
    raw_scores = torch.matmul(x, w_attn)
    attn = entmax15(raw_scores, dim=-1)

    exact_zeros = (attn == 0.0)
    assert exact_zeros.float().mean().item() > 0.50, "At least 50% of prototype edges are exact 0.0"
    assert torch.allclose(attn.sum(dim=-1), torch.ones(n_instances), atol=1e-5)

    # 2. Train for 20 optimization steps on a target cluster objective
    target_rep = torch.randn(n_instances, in_dim)
    initial_proto = prototypes.clone().detach()

    for step in range(20):
        optimizer.zero_grad()
        scores = torch.matmul(x, w_attn)
        alpha = entmax15(scores, dim=-1)
        recon = torch.matmul(alpha, prototypes)
        loss = torch.mean((recon - target_rep) ** 2)
        loss.backward()

        assert torch.isfinite(prototypes.grad).all()
        assert not torch.isnan(prototypes.grad).any()
        optimizer.step()

    # 3. Verify parameter updates across prototypes (no dead parameter freezing)
    delta = (prototypes - initial_proto).abs().sum(dim=-1)
    # Most or all prototypes should have updated positions
    updated_prototypes = (delta > 1e-4).sum().item()
    assert updated_prototypes >= 12, f"At least 12 of 16 prototypes updated; got {updated_prototypes}"
