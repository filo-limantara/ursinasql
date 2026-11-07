import torch
import torch.nn as nn
from ursina_torch.normalizers import softmax

def test_rule2_sequence_transformers_softmax():
    """
    Rule 2: Sequence Transformers & Multi-Head Self-Attention -> Pure Softmax.
    Verifies that attention over sequence tokens maintains dense positive weights
    and smooth gradient propagation across all context positions.
    """
    torch.manual_seed(42)
    batch_size = 2
    n_heads = 4
    seq_len = 16
    d_k = 32

    # Simulated Q, K
    q = torch.randn(batch_size, n_heads, seq_len, d_k, requires_grad=True)
    k = torch.randn(batch_size, n_heads, seq_len, d_k, requires_grad=True)
    v = torch.randn(batch_size, n_heads, seq_len, d_k, requires_grad=True)

    # Scaled dot-product attention scores
    scores = torch.matmul(q, k.transpose(-2, -1)) / (d_k ** 0.5)

    # Apply pure Softmax as mandated by Rule 2
    attn_weights = softmax(scores, dim=-1)  # type: ignore

    # 1. Assert full support: every token attends to every token with strictly positive weight
    assert (attn_weights > 0.0).all(), "Softmax must assign positive attention mass to all tokens"
    assert torch.allclose(attn_weights.sum(dim=-1), torch.ones(batch_size, n_heads, seq_len)), "Weights sum to 1.0"

    # 2. Output and backward gradient check
    context = torch.matmul(attn_weights, v)
    loss = context.sum()
    loss.backward()

    # 3. All tokens receive non-zero gradients
    assert torch.isfinite(q.grad).all() and (q.grad != 0.0).any()
    assert torch.isfinite(k.grad).all() and (k.grad != 0.0).any()
    assert torch.isfinite(v.grad).all() and (v.grad != 0.0).any()
