# HMAC-SHA256: 400afd4a2b8ea25761c73e74ace92c1855ed7c41fed6a9bc135490d97ee8e489
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.retrieval.feedback\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n    Asynchronous Feedback Ring Buffer & Micro-Batch Optimizer for Plan 30.\n    Ties retrieval ranking directly to the Human Escalation Rate ($12 call center penalty).\n    \n    Mathematical Formulation:\n        Escalation Event: Loss = $12 (failure)\n        Resolution Event: Loss = $0  (success)\n    \n    Targeted Micro-Batch Optimization:\n        u_curr <- u_curr - eta_u · (1/B) sum_{b=1}^B grad_{u} L_b\n        theta  <- theta  - eta_theta · (1/B) sum_{b=1}^B grad_{theta} L_b\n    \n    Security & Data Invariants:\n    1. Zero Document Drift: Knowledge base vectors and indices are NEVER mutated.\n    2. Zero Query Latency: Queries append feedback in O(1) time without blocking read pools.\n    3. User Vector Bounding: User state norms are clamped to prevent unbounded divergence.\n    '
    import collections
    import threading
    import time
    from dataclasses import dataclass
    from typing import Any, Dict, List, Optional, Tuple, Union
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    __all__ = ['FeedbackEvent', 'FeedbackRingBuffer', 'MicroBatchFeedbackOptimizer', 'OptimizationMetrics']

    @dataclass
    class FeedbackEvent:
        """Represents a customer retrieval outcome event."""
        user_id: Union[int, str]
        query_vec: torch.Tensor
        alpha: float
        outcome: float
        timestamp: float = 0.0

        def __post_init__(self):
            if self.timestamp == 0.0:
                self.timestamp = time.time()

    @dataclass
    class OptimizationMetrics:
        """Metrics produced by a micro-batch optimization step."""
        events_processed: int
        avg_loss: float
        total_penalty: float
        users_updated: int

    class FeedbackRingBuffer:
        """Thread-safe, bounded ring buffer for customer escalation and resolution events."""

        def __init__(self, max_capacity: int=10000) -> None:
            self.max_capacity = max_capacity
            self._queue: collections.deque[FeedbackEvent] = collections.deque(maxlen=max_capacity)
            self._lock = threading.Lock()

        def append(self, event: FeedbackEvent) -> None:
            """Append an outcome event in O(1) lock time."""
            with self._lock:
                self._queue.append(event)

        def drain(self, batch_size: int=50) -> List[FeedbackEvent]:
            """Atomically pull up to batch_size events for optimization."""
            with self._lock:
                batch = []
                for _solidthon_iter in range(100000):
                    if not (self._queue and len(batch) < batch_size):
                        break
                    batch.append(self._queue.popleft())
                else:
                    raise SolidthonLoopLimitExceeded('Loop limit of 100000 exceeded.')
                return batch

        def __len__(self) -> int:
            with self._lock:
                return len(self._queue)

    class MicroBatchFeedbackOptimizer:
        """Asynchronously optimizes active user embeddings and retrieval gating head."""

        def __init__(self, engine: Any, user_embeddings: Optional[Dict[Union[int, str], torch.Tensor]]=None, lr_user: float=0.05, lr_head: float=0.01, escalation_cost: float=12.0, max_user_norm: float=5.0) -> None:
            """Initialize MicroBatchFeedbackOptimizer.
    
            Args:
                engine: HybridRetrievalEngine instance.
                user_embeddings: Dictionary or mapping of user_id -> torch.Tensor (Du,).
                lr_user: Learning rate for active customer embeddings.
                lr_head: Learning rate for RetrievalGatingHead.
                escalation_cost: Dollar penalty associated with human call center escalation ($12.0).
                max_user_norm: Maximum allowed L2 norm for customer state vectors.
            """
            self.engine = engine
            self.user_embeddings: Dict[Union[int, str], torch.Tensor] = user_embeddings if user_embeddings is not None else {}
            self.lr_user = lr_user
            self.lr_head = lr_head
            self.escalation_cost = escalation_cost
            self.max_user_norm = max_user_norm
            self.buffer = FeedbackRingBuffer(max_capacity=10000)
            self.param_optimizer = torch.optim.Adam(list(self.engine.gating_head.parameters()) + list(self.engine.adapter.parameters()), lr=self.lr_head)

        def register_user(self, user_id: Union[int, str], initial_tensor: Optional[torch.Tensor]=None) -> torch.Tensor:
            """Registers a customer embedding, initialized to zeros if not provided."""
            if user_id not in self.user_embeddings:
                u_dim = getattr(self.engine, 'user_dim', 64)
                if initial_tensor is not None:
                    t = initial_tensor.clone().detach().requires_grad_(True)
                else:
                    t = torch.zeros(u_dim, dtype=torch.float32, requires_grad=True)
                self.user_embeddings[user_id] = t
            return self.user_embeddings[user_id]

        def record_feedback(self, user_id: Union[int, str], query_vec: torch.Tensor, alpha: float, escalated: bool) -> None:
            """Enqueues a customer interaction outcome event into the ring buffer."""
            outcome_val = 1.0 if escalated else 0.0
            q_copy = query_vec.detach().cpu().clone()
            event = FeedbackEvent(user_id=user_id, query_vec=q_copy, alpha=alpha, outcome=outcome_val)
            self.buffer.append(event)

        def step(self, batch_size: int=50) -> OptimizationMetrics:
            """Executes a micro-batch optimization pass over accumulated feedback events.
    
            Returns:
                OptimizationMetrics summary.
            """
            events = self.buffer.drain(batch_size=batch_size)
            if not events:
                return OptimizationMetrics(events_processed=0, avg_loss=0.0, total_penalty=0.0, users_updated=0)
            total_loss = 0.0
            total_penalty = 0.0
            users_touched = set()
            self.param_optimizer.zero_grad()
            user_grads: Dict[Union[int, str], List[torch.Tensor]] = collections.defaultdict(list)
            for ev in events:
                u_curr = self.register_user(ev.user_id)
                if not u_curr.requires_grad:
                    u_curr.requires_grad_(True)
                q_vec = ev.query_vec
                alpha_pred = self.engine.gating_head(q_vec, u_curr, as_float=False)
                if alpha_pred.ndim > 0:
                    alpha_pred = alpha_pred.squeeze()
                penalty = ev.outcome * self.escalation_cost
                total_penalty += penalty
                if ev.outcome > 0.5:
                    target_alpha = 0.1 if ev.alpha > 0.5 else 0.9
                    target_t = torch.tensor(target_alpha, device=alpha_pred.device, dtype=alpha_pred.dtype)
                    gating_loss = penalty * F.binary_cross_entropy(alpha_pred, target_t)
                else:
                    target_t = torch.tensor(ev.alpha, device=alpha_pred.device, dtype=alpha_pred.dtype)
                    gating_loss = 1.0 * F.binary_cross_entropy(alpha_pred, target_t)
                q_adapted = self.engine.adapter(q_vec, u_curr)
                user_reg = 0.01 * torch.norm(u_curr) ** 2
                loss_event = gating_loss + user_reg
                total_loss += loss_event.item()
                loss_event.backward()
                if u_curr.grad is not None:
                    user_grads[ev.user_id].append(u_curr.grad.clone())
                    u_curr.grad.zero_()
            self.param_optimizer.step()
            for u_id, grads in user_grads.items():
                if not grads:
                    continue
                u_curr = self.user_embeddings[u_id]
                avg_grad = torch.stack(grads).mean(dim=0)
                with torch.no_grad():
                    u_curr.sub_(self.lr_user * avg_grad)
                    norm = torch.norm(u_curr, p=2)
                    if norm > self.max_user_norm:
                        u_curr.mul_(self.max_user_norm / (norm + 1e-09))
                    users_touched.add(u_id)
            avg_loss = total_loss / len(events) if events else 0.0
            return OptimizationMetrics(events_processed=len(events), avg_loss=avg_loss, total_penalty=total_penalty, users_updated=len(users_touched))
finally:
    system.watchdog.stop()
    system.exit_sandbox()