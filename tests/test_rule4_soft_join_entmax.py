import torch
from ursina_torch.normalizers import entmax15

def test_rule4_soft_join_entmax():
    """
    Rule 4: Soft-JOIN (Cross-table entity resolution, matching Table A to Table B) -> 1.5-entmax.
    Verifies that cross-table join relaxations achieve high structural sparsity (exact zeros),
    compressing O(N * M) Cartesian pairs, while maintaining continuous gradient backprop.
    """
    torch.manual_seed(42)
    n_table_a = 50
    m_table_b = 100
    embed_dim = 16

    # Embedding representations of Table A keys and Table B keys
    keys_a = torch.randn(n_table_a, embed_dim, requires_grad=True)
    keys_b = torch.randn(m_table_b, embed_dim, requires_grad=True)

    # Compute raw pairwise cross-table match scores
    raw_scores = torch.matmul(keys_a, keys_b.t()) / (embed_dim ** 0.5)

    # Apply 1.5-entmax as mandated by Rule 4
    join_matrix = entmax15(raw_scores, dim=-1)

    # 1. Assert exact zeros: true sparsity > 70%
    exact_zeros = (join_matrix == 0.0)
    sparsity_ratio = exact_zeros.float().mean().item()
    assert sparsity_ratio > 0.70, f"Soft-JOIN with 1.5-entmax must achieve high sparsity; got {sparsity_ratio:.2%}"

    # 2. Assert rows sum to 1.0 (valid probability distribution)
    row_sums = join_matrix.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones(n_table_a), atol=1e-5), "All join rows must sum to 1.0"

    # 3. Simulate downstream join feature extraction
    table_b_features = torch.randn(m_table_b, 32)
    joined_features = torch.matmul(join_matrix, table_b_features)
    assert joined_features.shape == (n_table_a, 32)

    # 4. Backward pass gradient stability
    loss = joined_features.sum()
    loss.backward()

    assert torch.isfinite(keys_a.grad).all(), "Table A key gradients must be finite"
    assert torch.isfinite(keys_b.grad).all(), "Table B key gradients must be finite"
    assert not torch.isnan(keys_a.grad).any(), "Zero NaNs in Table A gradients"
    assert not torch.isnan(keys_b.grad).any(), "Zero NaNs in Table B gradients"
