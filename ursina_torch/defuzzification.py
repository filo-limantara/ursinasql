# HMAC-SHA256: b6861d271cd2a82924cb17622808843aedc67cef0b2c601dad3ba27503c5d4ba
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    import torch

    def wtaver(weights, features):
        """
        Computes the weighted average.
        weights: [N, ..., C] tensor of weights.
        features: [N, ..., C] tensor of features.
        returns: [N, ...] tensor of weighted features.
        """
        if weights.shape[-1] != features.shape[-1]:
            raise ValueError(f'Shape mismatch: weights last dim {weights.shape[-1]} != features last dim {features.shape[-1]}')
        return torch.sum(weights * features, dim=-1)
finally:
    system.watchdog.stop()
    system.exit_sandbox()