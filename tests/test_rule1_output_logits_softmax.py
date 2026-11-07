import torch
import torch.nn as nn
from ursina_torch.normalizers import softmax, entmax15

def test_rule1_output_logits_softmax_numerical_stability():
    """
    Rule 1: Final Output Logits / Probabilities -> Pure Softmax.
    Verifies that output probabilities with Cross-Entropy loss require Softmax.
    If a probability is forced to literal 0.0 on the true class, -log(0) collapses to inf/NaN.
    Softmax guarantees strictly positive support (p_i > 0) across all classes.
    """
    torch.manual_seed(42)
    logits = torch.tensor([[10.0, -10.0, -10.0]], requires_grad=True)
    target = torch.tensor([2]) # True class is class 2 (which has very low logit -10.0)

    # 1. Pure Softmax evaluation with Cross-Entropy Loss
    probs_soft = softmax(logits, dim=-1) # type: ignore
    assert (probs_soft > 0.0).all(), "Softmax must assign non-zero probability to all classes"
    loss_soft = -torch.log(probs_soft[0, target])
    assert torch.isfinite(loss_soft), "Softmax loss must be finite"
    loss_soft.backward()
    assert torch.isfinite(logits.grad).all(), "Softmax backward gradient must be finite"

    # 2. Entmax15 on the same low-logit coordinate
    # Entmax correctly zeroes out class 2 because it is far below threshold tau
    logits_ent = torch.tensor([[10.0, -10.0, -10.0]], requires_grad=True)
    probs_ent = entmax15(logits_ent, dim=-1)
    assert probs_ent[0, 2].item() == 0.0, "Entmax correctly prunes the low-scoring class to exact 0.0"

    # In naive Cross-Entropy (-log p), log(0.0) produces inf, causing infinite loss
    loss_naive = -torch.log(probs_ent[0, 2])
    assert torch.isinf(loss_naive), "-log(0.0) must produce inf, confirming Rule 1 necessity"
