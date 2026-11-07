# HMAC-SHA256: 970c75f2b8527fe870df1dd3725108c3c5da69247657dda3f0cb255e9ec605a4
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    '\n    ursinas_core.retrieval\n    ~~~~~~~~~~~~~~~~~~~~~~\n    Enterprise Hybrid Retrieval & Personalization Engine for UrsinaSQL.\n    '
    from .adapter import UserQueryAdapter
    from .gating import RetrievalGatingHead
    from .engine import HybridRetrievalEngine, RetrievalResult, attach_dataframe_search_method
    from .feedback import FeedbackEvent, FeedbackRingBuffer, MicroBatchFeedbackOptimizer, OptimizationMetrics
    __all__ = ['UserQueryAdapter', 'RetrievalGatingHead', 'HybridRetrievalEngine', 'RetrievalResult', 'attach_dataframe_search_method', 'FeedbackEvent', 'FeedbackRingBuffer', 'MicroBatchFeedbackOptimizer', 'OptimizationMetrics']
finally:
    system.watchdog.stop()
    system.exit_sandbox()