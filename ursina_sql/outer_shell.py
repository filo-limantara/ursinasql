"""Plan 42 Phase 4 — Fuel-Bounded Outer Shell & Persistent Multi-Optimizer Runtime.

Architecture:
- **Total Differentiable Inner Core** (SQL queries with `REPEAT K` / `SCAN K` / `MAX_DEPTH K`):
  guaranteed finite DAG execution inside compiled PyTorch models.
- **Fuel-Bounded Outer Shell** (`outer_shell.py`):
  orchestrates alternating multi-optimizer steps (`GAN` / `WGAN-GP` / `VAE-JG`), dynamic
  table/codebook evolution (`GNG` / `OS-ELM`), and environment rollouts (`REINFORCE` / `PPO`)
  with mandatory compile-time integer fuel bounds (`1 <= MAX_ITER <= HARD_MAX_ITER`),
  persistent optimizer state across iterations, SEC-5 AST code validation, and zero
  arbitrary `eval`/`exec` or unbounded `WHILE` loops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .executor import _validate_generated_code
from .shape_inference import UrsinasCompilerError


HARD_MAX_ITER: int = 10_000
HARD_MAX_REPEAT: int = 100

_FORBIDDEN_OUTER_TOKENS = re.compile(
    r"\b(?:WHILE|LOOP|EXEC|EVAL|IMPORT|OPEN|SYSTEM|SUBPROCESS|OS)\b|__",
    flags=re.IGNORECASE,
)


def _raise_outer_error(message: str) -> None:
    raise UrsinasCompilerError(message, None, None, None, None)


def _resolve_model_device(model: nn.Module) -> torch.device:
    """Resolve parameter/buffer device cleanly without touching TrainingSpec internals."""
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _coerce_table_override(val: Any, device: torch.device) -> torch.Tensor:
    """Convert numpy/pandas/Tensor table overrides into detached tensors on target device."""
    if hasattr(val, "to_tensor") and callable(val.to_tensor):
        t = val.to_tensor()
    elif isinstance(val, pd.DataFrame):
        arr = val.to_numpy()
        dtype = torch.long if np.issubdtype(arr.dtype, np.integer) else torch.float32
        t = torch.as_tensor(arr, dtype=dtype)
    elif isinstance(val, np.ndarray):
        dtype = torch.long if np.issubdtype(val.dtype, np.integer) else torch.float32
        t = torch.as_tensor(val, dtype=dtype)
    elif torch.is_tensor(val):
        t = val
    else:
        t = torch.as_tensor(val, dtype=torch.float32)

    if t.device != device:
        t = t.to(device=device)
    return t


def _build_optimizer(
    params: Sequence[nn.Parameter],
    opt_name: str,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    name = (opt_name or "adamw").strip().strip("'\"").lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


class CompiledStep:
    """Compiled UrsinaSQL model bound to a persistent PyTorch optimizer for outer-loop stepping."""

    def __init__(
        self,
        conn: Any,
        sql: str,
        *,
        name: str = "step",
        trainable_params: Optional[Sequence[str]] = None,
        lr: Optional[float] = None,
        optimizer: Optional[str] = None,
        weight_decay: Optional[float] = None,
        grad_clip: Optional[float] = None,
        skip_lark: bool = False,
    ) -> None:
        if not isinstance(sql, str) or "model_mode" not in sql.lower() or "compile" not in sql.lower():
            _raise_outer_error(
                f"CompiledStep '{name}' requires SQL CONFIG with model_mode = 'compile'."
            )
        self.name = name
        self.conn = conn
        self.sql = sql
        self.loss_history: List[float] = []

        cur = conn.cursor()
        cur.execute(sql, skip_lark=skip_lark)
        code = cur.get_sql_code() or ""
        if code:
            _validate_generated_code(code)
        self.generated_code = code

        model = cur.get_dataframe()
        if not isinstance(model, nn.Module):
            _raise_outer_error(
                f"CompiledStep '{name}' expected compiled nn.Module, got {type(model).__name__}."
            )
        self.model: nn.Module = model
        self.device: torch.device = _resolve_model_device(model)
        self.params: List[nn.Parameter] = self._select_trainable_params(trainable_params)
        if not self.params:
            _raise_outer_error(f"CompiledStep '{name}' has zero trainable parameters.")

        spec = getattr(model, "spec", None)
        eff_lr = float(lr if lr is not None else getattr(spec, "lr", 0.01))
        eff_opt = str(optimizer if optimizer is not None else getattr(spec, "optimizer", "adamw"))
        eff_wd = float(weight_decay if weight_decay is not None else getattr(spec, "weight_decay", 1e-4))
        eff_clip = 1.0 if grad_clip is None and getattr(spec, "grad_clip", None) is None else float(
            grad_clip if grad_clip is not None else getattr(spec, "grad_clip", 1.0)
        )
        self.grad_clip: Optional[float] = eff_clip if eff_clip > 0 else None
        self.optimizer: torch.optim.Optimizer = _build_optimizer(self.params, eff_opt, eff_lr, eff_wd)

    def _select_trainable_params(self, trainable_params: Optional[Sequence[str]]) -> List[nn.Parameter]:
        named = dict(self.model.named_parameters())
        selected: List[nn.Parameter] = []
        seen_ids: set[int] = set()

        if trainable_params is None:
            for _, p in named.items():
                if p.requires_grad and id(p) not in seen_ids:
                    selected.append(p)
                    seen_ids.add(id(p))
            return selected

        for req in trainable_params:
            candidates = [req, f"p_{req}"]
            matched: Optional[nn.Parameter] = None
            for cand in candidates:
                if cand in named:
                    matched = named[cand]
                    break
            if matched is None:
                avail = sorted(k for k in named if not k.startswith("p_df_"))
                _raise_outer_error(
                    f"CompiledStep '{self.name}' could not find trainable parameter '{req}'. Available: {avail}"
                )
            if not matched.requires_grad:
                _raise_outer_error(
                    f"Parameter '{req}' in CompiledStep '{self.name}' has requires_grad=False."
                )
            if id(matched) not in seen_ids:
                selected.append(matched)
                seen_ids.add(id(matched))
        return selected

    def step(self, **table_overrides: Any) -> float:
        """Execute one persistent forward/backward/optimizer step with optional live table overrides."""
        self.model.train()
        self.optimizer.zero_grad()

        kwargs = {
            name: _coerce_table_override(val, self.device)
            for name, val in table_overrides.items()
        }
        outputs = self.model(None, **kwargs)
        if not isinstance(outputs, tuple) or len(outputs) < 2:
            _raise_outer_error(
                f"CompiledStep '{self.name}' expected (forward_out, loss) tuple during training."
            )
        loss = outputs[1]
        if not torch.is_tensor(loss):
            loss = torch.as_tensor(loss, dtype=torch.float32, device=self.device)
        if not torch.isfinite(loss).all():
            raise RuntimeError(f"Non-finite loss encountered in CompiledStep '{self.name}': {loss}")

        loss.backward()
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.params, max_norm=self.grad_clip)
        self.optimizer.step()

        loss_val = float(loss.detach().cpu().mean().item())
        self.loss_history.append(loss_val)
        return loss_val

    def eval(self, **table_overrides: Any) -> torch.Tensor:
        """Evaluate forward pass cleanly under no_grad and return detached CPU tensor."""
        self.model.eval()
        kwargs = {
            name: _coerce_table_override(val, self.device)
            for name, val in table_overrides.items()
        }
        with torch.no_grad():
            out = self.model(None, **kwargs)
            if isinstance(out, tuple):
                out = out[0]
            return out.detach().cpu()


@dataclass
class _Action:
    kind: str  # "step" | "callback" | "break_if"
    target: str = ""
    repeat: int = 1
    inputs_fn: Optional[Callable[[int, int], Dict[str, Any]]] = None
    predicate: Optional[Callable[[int, "FuelBoundedProcedure"], bool]] = None


@dataclass
class ProcedureResult:
    """Audited summary returned by a fuel-bounded outer procedure run."""

    name: str
    fuel_used: int
    max_iter: int
    stop_reason: str
    history: Dict[str, List[float]] = field(default_factory=dict)
    tables: Dict[str, Any] = field(default_factory=dict)
    steps: Dict[str, CompiledStep] = field(default_factory=dict)


class FuelBoundedProcedure:
    """Strictly bounded outer orchestrator (`1 <= MAX_ITER <= HARD_MAX_ITER`) over CompiledSteps."""

    def __init__(self, conn: Any, *, max_iter: int, name: str = "procedure") -> None:
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or not (1 <= max_iter <= HARD_MAX_ITER):
            _raise_outer_error(
                f"Procedure '{name}' MAX_ITER must be an integer in [1, {HARD_MAX_ITER}], got {max_iter!r}."
            )
        self.conn = conn
        self.max_iter = max_iter
        self.name = name
        self.steps: Dict[str, CompiledStep] = {}
        self.callbacks: Dict[str, Callable[[int, "FuelBoundedProcedure"], None]] = {}
        self.state: Dict[str, Any] = {}
        self.actions: List[_Action] = []
        self.history: Dict[str, List[float]] = {}

    def register_step(self, name: str, step: CompiledStep) -> None:
        self.steps[name] = step
        self.history.setdefault(name, [])

    def register_callback(self, name: str, fn: Callable[[int, "FuelBoundedProcedure"], None]) -> None:
        if not callable(fn):
            _raise_outer_error(f"Outer callback '{name}' must be callable.")
        self.callbacks[name] = fn

    def add_step_action(
        self,
        step_name: str,
        *,
        repeat: int = 1,
        inputs_fn: Optional[Callable[[int, int], Dict[str, Any]]] = None,
    ) -> None:
        if step_name not in self.steps:
            _raise_outer_error(f"Unknown CompiledStep '{step_name}' in procedure '{self.name}'.")
        if isinstance(repeat, bool) or not isinstance(repeat, int) or not (1 <= repeat <= HARD_MAX_REPEAT):
            _raise_outer_error(
                f"STEP '{step_name}' REPEAT must be in [1, {HARD_MAX_REPEAT}], got {repeat!r}."
            )
        self.actions.append(_Action(kind="step", target=step_name, repeat=repeat, inputs_fn=inputs_fn))

    def add_callback_action(self, callback_name: str) -> None:
        if callback_name not in self.callbacks:
            _raise_outer_error(f"Unknown callback '{callback_name}' in procedure '{self.name}'.")
        self.actions.append(_Action(kind="callback", target=callback_name))

    def add_early_stop(self, predicate: Callable[[int, "FuelBoundedProcedure"], bool]) -> None:
        self.actions.append(_Action(kind="break_if", predicate=predicate))

    def _run_step_action(self, action: _Action, iteration: int) -> None:
        step = self.steps[action.target]
        for sub_idx in range(action.repeat):
            overrides = action.inputs_fn(iteration, sub_idx) if action.inputs_fn is not None else {}
            loss_val = step.step(**overrides)
            self.history[action.target].append(loss_val)

    def run(self) -> ProcedureResult:
        """Execute at most `self.max_iter` bounded outer steps with deterministic termination."""
        if not self.actions:
            _raise_outer_error(f"Procedure '{self.name}' contains zero actions.")

        fuel_used = 0
        stop_reason = "max_iter"
        for it in range(self.max_iter):
            fuel_used = it + 1
            broke = False
            for action in self.actions:
                if action.kind == "step":
                    self._run_step_action(action, it)
                elif action.kind == "callback":
                    self.callbacks[action.target](it, self)
                elif action.kind == "break_if" and action.predicate is not None:
                    if bool(action.predicate(it, self)):
                        stop_reason = "early_stop"
                        broke = True
                        break
            if broke:
                break

        tables = dict(self.conn._context.data_frames) if hasattr(self.conn, "_context") else {}
        return ProcedureResult(
            name=self.name,
            fuel_used=fuel_used,
            max_iter=self.max_iter,
            stop_reason=stop_reason,
            history={k: list(v) for k, v in self.history.items()},
            tables=tables,
            steps=dict(self.steps),
        )


_PROC_HEADER_RE = re.compile(
    r"^\s*PROCEDURE\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*MAX_ITER\s+(-?\d+)\s*\)\s*BEGIN\s*(.*?)\s*END\s*;?\s*$",
    flags=re.IGNORECASE | re.DOTALL,
)
_STEP_STMT_RE = re.compile(
    r"^STEP\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+REPEAT\s+(-?\d+))?$",
    flags=re.IGNORECASE,
)
_CALL_STMT_RE = re.compile(r"^CALL\s+([A-Za-z_][A-Za-z0-9_]*)$", flags=re.IGNORECASE)
_BREAK_STMT_RE = re.compile(
    r"^BREAK\s+IF\s+([A-Za-z_][A-Za-z0-9_]*)\.loss\s*(<=|>=|<|>)\s*(-?\d+(?:\.\d+)?)$",
    flags=re.IGNORECASE,
)


def _build_loss_predicate(step_name: str, op: str, thresh: float) -> Callable[[int, FuelBoundedProcedure], bool]:
    def _pred(_it: int, proc: FuelBoundedProcedure) -> bool:
        hist = proc.history.get(step_name, [])
        if not hist:
            return False
        v = hist[-1]
        if op == "<":
            return v < thresh
        if op == "<=":
            return v <= thresh
        if op == ">":
            return v > thresh
        return v >= thresh

    return _pred


def parse_and_run_procedure(
    proc_sql: str,
    conn: Any,
    steps: Dict[str, CompiledStep],
    *,
    callbacks: Optional[Dict[str, Callable[[int, FuelBoundedProcedure], None]]] = None,
    step_inputs: Optional[Dict[str, Callable[[int, int], Dict[str, Any]]]] = None,
) -> ProcedureResult:
    """Parse and run a fuel-bounded declarative `PROCEDURE ... (MAX_ITER K) BEGIN ... END` block."""
    if not isinstance(proc_sql, str) or not proc_sql.strip():
        _raise_outer_error("Empty PROCEDURE block.")
    m_bad = _FORBIDDEN_OUTER_TOKENS.search(proc_sql)
    if m_bad:
        _raise_outer_error(
            f"SEC-5 Outer Shell rejected forbidden construct '{m_bad.group(0)}' in PROCEDURE."
        )

    m_hdr = _PROC_HEADER_RE.match(proc_sql)
    if not m_hdr:
        _raise_outer_error(
            "Invalid PROCEDURE syntax. Expected: PROCEDURE <name> (MAX_ITER <K>) BEGIN ... END"
        )
    proc_name = m_hdr.group(1)
    max_iter = int(m_hdr.group(2))
    body_text = m_hdr.group(3)

    proc = FuelBoundedProcedure(conn, max_iter=max_iter, name=proc_name)
    for s_name, s_obj in steps.items():
        proc.register_step(s_name, s_obj)
    for c_name, c_fn in (callbacks or {}).items():
        proc.register_callback(c_name, c_fn)

    statements = [s.strip() for s in body_text.split(";") if s.strip()]
    if not statements:
        _raise_outer_error(f"PROCEDURE '{proc_name}' BEGIN ... END block cannot be empty.")

    inputs_map = step_inputs or {}
    for stmt in statements:
        if m_step := _STEP_STMT_RE.match(stmt):
            s_name = m_step.group(1)
            rep = int(m_step.group(2)) if m_step.group(2) is not None else 1
            proc.add_step_action(s_name, repeat=rep, inputs_fn=inputs_map.get(s_name))
        elif m_call := _CALL_STMT_RE.match(stmt):
            proc.add_callback_action(m_call.group(1))
        elif m_brk := _BREAK_STMT_RE.match(stmt):
            s_name, op, raw_thr = m_brk.group(1), m_brk.group(2), float(m_brk.group(3))
            if s_name not in proc.steps:
                _raise_outer_error(f"BREAK IF references unknown CompiledStep '{s_name}'.")
            proc.add_early_stop(_build_loss_predicate(s_name, op, raw_thr))
        else:
            _raise_outer_error(f"Unsupported or invalid statement in PROCEDURE '{proc_name}': {stmt!r}")

    return proc.run()
