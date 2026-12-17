"""Plan 42 Phase 4 Flagship (#174) — Outer MCTS (`ursinasql.lark`) + Inner UrsinaSQL Test-Time Training for ARC-AGI Grids."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from lark import Lark
import numpy as np
import pandas as pd
import sqlglot
import torch

import ursinas_dbapi as db
from ursina_sql.executor import _validate_generated_code
import ursina_sql.language as ul
from ursina_sql.shape_inference import UrsinasCompilerError
from ursina_sql.ursinasqlv2 import UrsinaSQL


NUM_ARC_COLORS: int = 10
HARD_MAX_ROLLOUTS: int = 200
_PKG_LARK_PATH = Path(__file__).resolve().parent / "ursinasql.lark"


@lru_cache(maxsize=1)
def _get_cached_lark_parser() -> Lark:
    """Load cached LALR(1) interactive parser from the canonical ursinasql.lark grammar."""
    return Lark(_PKG_LARK_PATH.read_text(encoding="utf-8"), start="start", parser="lalr")


def _sql_loc(sql: str) -> int:
    return sum(1 for ln in sql.splitlines() if ln.strip() and not ln.strip().startswith("--"))


def encode_arc_grid(
    in_grid: Sequence[Sequence[int]] | np.ndarray,
    out_grid: Optional[Sequence[Sequence[int]] | np.ndarray] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Encode an `(H, W)` integer ARC grid (`0..9`) into a pure relational pixel table.

    Columns (43 total, strictly derived from `in_grid` only — zero target leakage):
    - `0:10`:  center pixel color one-hot (`c0..c9`)
    - `10:20`: 4-neighbor (up/down/left/right) color counts / 4.0 (`nb0..nb9`)
    - `20:30`: horizontally mirrored `(r, W - 1 - c)` pixel one-hot (`mh0..mh9`)
    - `30:40`: vertically mirrored `(H - 1 - r, c)` pixel one-hot (`mv0..mv9`)
    - `40:43`: normalized row `r_norm`, col `c_norm`, and border indicator `is_border`
    """
    arr = np.asarray(in_grid, dtype=np.int64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"ARC input grid must be a non-empty 2D matrix, got shape {arr.shape}")
    if np.any((arr < 0) | (arr >= NUM_ARC_COLORS)):
        raise ValueError(f"ARC grid colors must be in [0, {NUM_ARC_COLORS - 1}]")

    h, w = arr.shape
    n = h * w
    feats = np.zeros((n, 43), dtype=np.float32)

    cols: List[str] = (
        [f"c{k}" for k in range(NUM_ARC_COLORS)]
        + [f"nb{k}" for k in range(NUM_ARC_COLORS)]
        + [f"mh{k}" for k in range(NUM_ARC_COLORS)]
        + [f"mv{k}" for k in range(NUM_ARC_COLORS)]
        + ["r_norm", "c_norm", "is_border"]
    )

    h_denom = max(1, h - 1)
    w_denom = max(1, w - 1)
    idx = 0
    for r in range(h):
        for c in range(w):
            feats[idx, int(arr[r, c])] = 1.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    feats[idx, 10 + int(arr[nr, nc])] += 0.25
            feats[idx, 20 + int(arr[r, w - 1 - c])] = 1.0
            feats[idx, 30 + int(arr[h - 1 - r, c])] = 1.0
            feats[idx, 40] = float(r) / float(h_denom)
            feats[idx, 41] = float(c) / float(w_denom)
            feats[idx, 42] = 1.0 if (r in (0, h - 1) or c in (0, w - 1)) else 0.0
            idx += 1

    df_x = pd.DataFrame(feats, columns=cols)
    if out_grid is None:
        return df_x, None

    out_arr = np.asarray(out_grid, dtype=np.int64)
    if out_arr.shape != arr.shape:
        raise ValueError(f"Shape-preserving ARC task expected matching shapes, got {arr.shape} vs {out_arr.shape}")
    df_y = pd.DataFrame({"target": out_arr.reshape(-1)})
    return df_x, df_y


def encode_arc_pairs(
    pairs: Sequence[Tuple[Sequence[Sequence[int]] | np.ndarray, Sequence[Sequence[int]] | np.ndarray]]
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Tuple[pd.DataFrame, pd.DataFrame]]]:
    """Encode multiple `(in_grid, out_grid)` ARC pairs into concatenated tables + per-pair list."""
    per_pair: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    for g_in, g_out in pairs:
        fx, fy = encode_arc_grid(g_in, g_out)
        assert fy is not None
        per_pair.append((fx, fy))
    df_all_x = pd.concat([x for x, _ in per_pair], axis=0, ignore_index=True)
    df_all_y = pd.concat([y for _, y in per_pair], axis=0, ignore_index=True)
    return df_all_x, df_all_y, per_pair


class LarkGrammarGate:
    """Enforces LALR(1) interactive legality, lossless SQL->AST->SQL bijection, and SEC-5 validation."""

    def __init__(self) -> None:
        self.parser = _get_cached_lark_parser()

    def verify_interactive_prefix(self, prefix: str, expected_tokens: Sequence[str]) -> bool:
        """Check via Lark LALR(1) `parse_interactive` that every expected token is legal next."""
        ip = self.parser.parse_interactive(prefix)
        ip.exhaust_lexer()
        accepts = ip.accepts()
        return all(tok in accepts for tok in expected_tokens)

    def validate_sql_bijection(self, sql: str) -> Tuple[bool, str]:
        """Validate Lark parse + lossless `SQLGlot` UrsinaSQL AST roundtrip."""
        try:
            if ul.parse_sql(sql) is None:
                return False, "Lark parse returned None"
            ast1 = sqlglot.parse_one(sql, read=UrsinaSQL)
            roundtrip = ast1.sql(dialect=UrsinaSQL)
            if ul.parse_sql(roundtrip) is None:
                return False, "Lark failed on roundtripped SQL"
            ast2 = sqlglot.parse_one(roundtrip, read=UrsinaSQL)
            if ast1 != ast2:
                return False, "SQL->AST->SQL bijection mismatch"
            return True, ""
        except Exception as exc:
            return False, str(exc)


@dataclass(frozen=True)
class ARCProgramTemplate:
    family: str  # "color_map" | "ca_neighbor" | "symmetry_reflect"
    depth: str   # "linear" | "mlp16"
    lr: float = 0.06
    epochs: int = 80


def synthesize_arc_sql(spec: ARCProgramTemplate) -> str:
    """Synthesize a declarative UrsinaSQL program using `Tensor(auto, ...)` for an MCTS arm."""
    slice_end = {"color_map": 10, "ca_neighbor": 20, "symmetry_reflect": 43}[spec.family]
    if spec.depth == "linear":
        param_block = (
            f"Optimized Tensor({slice_end}, {NUM_ARC_COLORS}, init='xavier') w_out,\n"
            f"        Optimized Tensor(auto, init='zeros') b_out"
        )
        body_block = (
            f"raw_f as (select features(x) as f from df_features x),\n"
            f"    feat as (select raw_f.f[:, 0:{slice_end}] as v from raw_f),\n"
            f"    forward as (\n"
            f"        select matmul(feat.v, p.w_out) + p.b_out as logits from feat\n"
            f"    ),"
        )
        reg_term = "0.0005 * mean(p.w_out * p.w_out)"
    else:
        param_block = (
            f"Optimized Tensor({slice_end}, 16, init='kaiming_normal') w1,\n"
            f"        Optimized Tensor(auto, init='zeros') b1,\n"
            f"        Optimized Tensor(16, {NUM_ARC_COLORS}, init='xavier') w_out,\n"
            f"        Optimized Tensor(auto, init='zeros') b_out"
        )
        body_block = (
            f"raw_f as (select features(x) as f from df_features x),\n"
            f"    h1 as (\n"
            f"        select relu(matmul(raw_f.f[:, 0:{slice_end}], p.w1) + p.b1) as h from raw_f\n"
            f"    ),\n"
            f"    forward as (\n"
            f"        select matmul(h1.h, p.w_out) + p.b_out as logits from h1\n"
            f"    ),"
        )
        reg_term = "0.0005 * (mean(p.w1 * p.w1) + mean(p.w_out * p.w_out))"

    return f"""
    CONFIG {{
        model_mode = 'train', classtype = 'classifier', loss_id = 'loss_calc',
        optimizer = 'adamw', lr = {spec.lr}, epochs = {spec.epochs},
        compile_model = False, auto_scale = False
    }}
    with parameters p as (
        {param_block}
    ),
    {body_block}
    loss_calc as (
        select cross_entropy(forward.logits, df_target.target) + {reg_term} as loss_calc from forward
    )
    select * from forward
    """


def _train_and_eval_arc_sql(
    sql: str,
    train_x: pd.DataFrame,
    train_y: pd.DataFrame,
    eval_x: Optional[pd.DataFrame] = None,
) -> Tuple[float, Optional[torch.Tensor], bool]:
    """Train UrsinaSQL ARC candidate on train pairs, verify SEC-5, and optionally eval."""
    conn = db.connect(":memory:")
    try:
        conn.register("df_features", train_x)
        conn.register("df_target", train_y)
        cur = conn.cursor()
        cur.execute(sql)
        code = cur.get_sql_code() or ""
        sec5_ok = True
        if code:
            _validate_generated_code(code)
        model = cur.get_dataframe()
        model.eval()
        with torch.no_grad():
            tr_logits = model(df_features=train_x)
            if isinstance(tr_logits, tuple):
                tr_logits = tr_logits[0]
            tr_pred = tr_logits.argmax(dim=-1).detach().cpu().numpy()
            tr_acc = float((tr_pred == train_y["target"].to_numpy()).mean())
            eval_out = None
            if eval_x is not None:
                raw_ev = model(df_features=eval_x)
                if isinstance(raw_ev, tuple):
                    raw_ev = raw_ev[0]
                eval_out = raw_ev.detach().cpu()
        return tr_acc, eval_out, sec5_ok
    finally:
        conn.close()


@dataclass
class _MCTSNode:
    name: str
    parent: Optional["_MCTSNode"] = None
    spec: Optional[ARCProgramTemplate] = None
    children: List["_MCTSNode"] = field(default_factory=list)
    visits: int = 0
    total_value: float = 0.0
    evaluated: bool = False
    cached_reward: float = -1e9
    cached_sql: str = ""
    cached_train_acc: float = 0.0

    def uct(self, exploration_c: float = 0.8) -> float:
        if self.visits == 0:
            return float("inf")
        p_visits = max(1, self.parent.visits if self.parent is not None else self.visits)
        return (self.total_value / self.visits) + exploration_c * math.sqrt(math.log(p_visits) / self.visits)


@dataclass
class ARCSolveResult:
    """Result from bounded MCTS (`ursinasql.lark`) + inner UrsinaSQL Test-Time Training."""

    best_sql: str
    best_family: str
    best_depth: str
    test_prediction: np.ndarray
    train_acc: float
    test_acc: float
    rollouts_used: int
    lark_validated: bool
    sec5_validated: bool


class ARCMCTSSolver:
    """Bounded UCT MCTS controller synthesizing Lark-legal UrsinaSQL grid solvers via TTT."""

    _FAMILIES: Tuple[str, ...] = ("color_map", "ca_neighbor", "symmetry_reflect")
    _DEPTHS: Tuple[str, ...] = ("linear", "mlp16")

    def __init__(self, *, max_rollouts: int = 12, exploration_c: float = 0.75, seed: int = 42) -> None:
        if isinstance(max_rollouts, bool) or not isinstance(max_rollouts, int) or not (1 <= max_rollouts <= HARD_MAX_ROLLOUTS):
            raise UrsinasCompilerError(
                f"ARCMCTSSolver max_rollouts must be in [1, {HARD_MAX_ROLLOUTS}], got {max_rollouts!r}.",
                None, None, None, None,
            )
        self.max_rollouts = max_rollouts
        self.exploration_c = exploration_c
        self.seed = seed
        self.gate = LarkGrammarGate()

    def _build_search_tree(self) -> _MCTSNode:
        root = _MCTSNode(name="root")
        for fam in self._FAMILIES:
            fam_node = _MCTSNode(name=fam, parent=root)
            for depth in self._DEPTHS:
                spec = ARCProgramTemplate(family=fam, depth=depth)
                fam_node.children.append(_MCTSNode(name=f"{fam}:{depth}", parent=fam_node, spec=spec))
            root.children.append(fam_node)
        return root

    def _score_template(
        self,
        spec: ARCProgramTemplate,
        df_all_x: pd.DataFrame,
        df_all_y: pd.DataFrame,
        per_pair: List[Tuple[pd.DataFrame, pd.DataFrame]],
    ) -> Tuple[float, str, float, bool, bool]:
        sql = synthesize_arc_sql(spec)
        lark_ok, err = self.gate.validate_sql_bijection(sql)
        if not lark_ok:
            raise UrsinasCompilerError(f"MCTS generated illegal SQL: {err}", None, None, None, None)

        torch.manual_seed(self.seed)
        tr_acc, _, sec5_ok = _train_and_eval_arc_sql(sql, df_all_x, df_all_y)

        # Generalization bonus: leave-one-pair-out TTT when >= 2 train pairs exist
        cv_acc = tr_acc
        if len(per_pair) >= 2 and tr_acc >= 0.85:
            hold_x, hold_y = per_pair[-1]
            sub_x = pd.concat([x for x, _ in per_pair[:-1]], axis=0, ignore_index=True)
            sub_y = pd.concat([y for _, y in per_pair[:-1]], axis=0, ignore_index=True)
            torch.manual_seed(self.seed)
            _, val_logits, sec5_cv = _train_and_eval_arc_sql(sql, sub_x, sub_y, eval_x=hold_x)
            sec5_ok = sec5_ok and sec5_cv
            if val_logits is not None:
                cv_pred = val_logits.argmax(dim=-1).numpy()
                cv_acc = float((cv_pred == hold_y["target"].to_numpy()).mean())

        # Favor simpler SQL programs cleanly on ties (`color_map` < `ca_neighbor` < `symmetry_reflect`)
        reward = 0.4 * tr_acc + 0.6 * cv_acc - 0.001 * _sql_loc(sql) - 0.0005 * (
            0 if spec.family == "color_map" else (1 if spec.family == "ca_neighbor" else 2)
        )
        return reward, sql, tr_acc, lark_ok, sec5_ok

    def solve(
        self,
        train_pairs: Sequence[Tuple[Sequence[Sequence[int]] | np.ndarray, Sequence[Sequence[int]] | np.ndarray]],
        test_input: Sequence[Sequence[int]] | np.ndarray,
        test_target: Optional[Sequence[Sequence[int]] | np.ndarray] = None,
    ) -> ARCSolveResult:
        """Search grammatical UrsinaSQL grid programs with bounded UCT MCTS and predict `test_input`."""
        if not self.gate.verify_interactive_prefix("SELECT * FROM ", ("TABLE_NAME", "CNAME")):
            raise UrsinasCompilerError("Lark interactive grammar token check failed.", None, None, None, None)

        df_all_x, df_all_y, per_pair = encode_arc_pairs(train_pairs)
        root = self._build_search_tree()

        best_node: Optional[_MCTSNode] = None
        best_reward = -1e9
        rollouts_used = 0
        all_lark_ok = True
        all_sec5_ok = True

        for _ in range(self.max_rollouts):
            # Select down MCTS tree using UCT
            node = root
            while node.children:
                node = max(node.children, key=lambda ch: ch.uct(self.exploration_c))
            assert node.spec is not None

            rollouts_used += 1
            if not node.evaluated:
                reward, sql, tr_acc, lark_ok, sec5_ok = self._score_template(
                    node.spec, df_all_x, df_all_y, per_pair
                )
                node.evaluated = True
                node.cached_reward = reward
                node.cached_sql = sql
                node.cached_train_acc = tr_acc
                all_lark_ok = all_lark_ok and lark_ok
                all_sec5_ok = all_sec5_ok and sec5_ok
                if reward > best_reward:
                    best_reward = reward
                    best_node = node
            else:
                reward = node.cached_reward

            # Backpropagate reward up to root
            cur: Optional[_MCTSNode] = node
            while cur is not None:
                cur.visits += 1
                cur.total_value += reward
                cur = cur.parent

        assert best_node is not None and best_node.spec is not None
        df_test_x, _ = encode_arc_grid(test_input)
        torch.manual_seed(self.seed)
        tr_acc, test_logits, final_sec5 = _train_and_eval_arc_sql(
            best_node.cached_sql, df_all_x, df_all_y, eval_x=df_test_x
        )
        assert test_logits is not None
        test_in_arr = np.asarray(test_input, dtype=np.int64)
        pred_grid = test_logits.argmax(dim=-1).numpy().reshape(test_in_arr.shape)
        test_acc = (
            float((pred_grid == np.asarray(test_target, dtype=np.int64)).mean())
            if test_target is not None
            else 0.0
        )

        return ARCSolveResult(
            best_sql=best_node.cached_sql,
            best_family=best_node.spec.family,
            best_depth=best_node.spec.depth,
            test_prediction=pred_grid,
            train_acc=tr_acc,
            test_acc=test_acc,
            rollouts_used=rollouts_used,
            lark_validated=all_lark_ok,
            sec5_validated=(all_sec5_ok and final_sec5),
        )
