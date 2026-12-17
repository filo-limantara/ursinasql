"""Plan 43b — HOL Phase 3 Tests: Finite Higher-Order Quantifiers & Differentiable Neuro-Symbolic Capstone."""

from __future__ import annotations

import hashlib
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, roc_auc_score
import sqlglot
import torch
import torch.nn as nn

import ursinas_dbapi as db
import ursina_sql.language as ul
from ursina_sql.executor import _validate_body_lines, _validate_generated_code
from ursina_sql.fol_lowering import validate_fol_guards
from ursina_sql.fol_types import fol_and, fol_implies, fol_not, fol_quant_agg_tensor
from ursina_sql.hol_lowering import lower_hol_with_metadata
from ursina_sql.shape_inference import UrsinasCompilerError
from ursina_sql.ursinasqlv2 import (
    DefineFunction,
    DefineType,
    ForAllFamily,
    LambdaCall,
    LambdaExpr,
    ThereExistsFamily,
    UrsinaSQL,
)
from tests.doc_registry import doc_example


def _assert_sec2_clean(code: str) -> None:
    """Verify SEC-2 generated code safety and ensure zero double-underscore internal names."""
    assert code, "Expected non-empty generated code"
    _validate_generated_code(code)
    lines = code.split("\n")
    body_start, body_end = None, None
    for i, line in enumerate(lines):
        if "__result_var_name__" in line:
            body_end = i
            break
    if body_end is not None:
        for i in range(body_end - 1, -1, -1):
            if lines[i].strip() == "try:":
                body_start = i + 1
                break
    if body_start is not None and body_end is not None and body_start < body_end:
        body = textwrap.dedent("\n".join(lines[body_start:body_end]))
        if body.strip():
            _validate_body_lines(body)
        assert "__fol_" not in body, f"Forbidden dunder FOL identifier in generated body:\n{body}"
        assert "__hol_" not in body, f"Forbidden dunder HOL identifier in generated body:\n{body}"


# ---------------------------------------------------------------------------
# 1. Crisp Finite HO Quantifiers, Relation Families & De Morgan Duality
# ---------------------------------------------------------------------------
@doc_example(
    id="hol.flagship.finite_ho_demorgan",
    layer="layer3_hol",
    section="reference/hol",
    title="Flagship HOL: Finite-Family Quantifiers & De Morgan Duality",
    order=30,
    grammar_rules=["hol_for_all_expr", "hol_there_exists_expr"],
    symbols=["connect"],
    summary="Quantify over explicit predicate/relation families combining closures, inline LAMBDAs, and De Morgan checks.",
)
def test_phase3_crisp_finite_ho_quantifiers_and_demorgan_duality():
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "salary": [40000.0, 65000.0, 99000.0, 72000.0],
    })
    df_pairs = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0],
        "b": [10.0, 20.0, 30.0, 40.0],
    })
    df_mgr = pd.DataFrame({"a": [1.0, 3.0], "b": [10.0, 30.0]})
    df_mentor = pd.DataFrame({"a": [2.0], "b": [20.0]})

    # 1a. Finite predicate family combining DEFINE PREDICATE + LET closure + inline LAMBDA + De Morgan duality
    # --8<-- [start:sql]
    sql_pred_fam = """
    DEFINE FUNCTION MakeMinFn(thr FLOAT) RETURNS PREDICATE(FLOAT) AS (LAMBDA (s FLOAT) -> s >= thr);
    LET Min50k = MakeMinFn(50000.0);
    DEFINE PREDICATE NotBannedId(v FLOAT) AS (v != 3.0);
    SELECT e.id AS id,
           FOR ALL (PREDICATE P IN (NotBannedId, LAMBDA (v) -> v >= 2.0) : P(e.id)) AS id_ok,
           FOR ALL Q IN (Min50k, LAMBDA (s) -> s < 90000.0) : (Q(e.salary)) AS sal_ok,
           NOT (FOR ALL P IN (NotBannedId, LAMBDA (v) -> v >= 2.0) : (P(e.id))) AS dm_lhs,
           THERE EXISTS P IN (NotBannedId, LAMBDA (v) -> v >= 2.0) : (NOT P(e.id)) AS dm_rhs
    FROM Employees e
    WHERE FOR ALL (PREDICATE P IN (NotBannedId, LAMBDA (v) -> v >= 2.0) : P(e.id))
      AND FOR ALL Q IN (Min50k, LAMBDA (s) -> s < 90000.0) : (Q(e.salary))
    """
    # --8<-- [end:sql]
    assert ul.parse_sql(sql_pred_fam) is not None
    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    cur = conn.cursor()
    cur.execute(sql_pred_fam)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    # Emp 1 (id<2), Emp 2 (id=2!=3, sal=65k ok), Emp 3 (id=3 banned, sal=99k), Emp 4 (id=4!=3, sal=72k ok) -> {2.0, 4.0}
    active = out[out["id"] > 0.0]
    np.testing.assert_allclose(sorted(active["id"].tolist()), [2.0, 4.0])

    # Unfiltered De Morgan equivalence check across all rows
    sql_dm = """
    DEFINE PREDICATE NotBannedId(v FLOAT) AS (v != 3.0);
    SELECT e.id AS id,
           NOT (FOR ALL P IN (NotBannedId, LAMBDA (v) -> v >= 2.0) : (P(e.id))) AS dm_lhs,
           THERE EXISTS P IN (NotBannedId, LAMBDA (v) -> v >= 2.0) : (NOT P(e.id)) AS dm_rhs
    FROM Employees e
    """
    conn_dm = db.connect(":memory:")
    conn_dm.register("Employees", df_emp)
    cur_dm = conn_dm.cursor()
    cur_dm.execute(sql_dm)
    out_dm = cur_dm.to_pandas()
    conn_dm.close()
    np.testing.assert_array_equal(out_dm["dm_lhs"].values.astype(bool), out_dm["dm_rhs"].values.astype(bool))
    np.testing.assert_array_equal(out_dm["dm_lhs"].values.astype(bool), [True, False, True, False])

    # 1b. Existential relation-family quantifier with both typed-param & 0-param DEFINE RELATION
    sql_rel_fam = """
    DEFINE RELATION DirectMgr(a FLOAT, b FLOAT) AS (SELECT a, b FROM MgrEdges);
    DEFINE RELATION Mentor() AS (SELECT a, b FROM MentorEdges);
    SELECT p.a AS a, p.b AS b,
           THERE EXISTS (RELATION R IN (DirectMgr, Mentor) : R(p.a, p.b)) AS any_rel
    FROM Pairs p
    """
    assert ul.parse_sql(sql_rel_fam) is not None
    conn_r = db.connect(":memory:")
    conn_r.register("Pairs", df_pairs)
    conn_r.register("MgrEdges", df_mgr)
    conn_r.register("MentorEdges", df_mentor)
    cur_r = conn_r.cursor()
    cur_r.execute(sql_rel_fam)
    _assert_sec2_clean(cur_r.get_sql_code())
    out_r = cur_r.to_pandas()
    conn_r.close()

    # Pairs (1,10) in Mgr, (2,20) in Mentor, (3,30) in Mgr, (4,40) in neither
    np.testing.assert_array_equal(out_r["any_rel"].values.astype(bool), [True, True, True, False])


# ---------------------------------------------------------------------------
# 2. Graded FUZZY Finite HO Quantifiers & GUARD-03 Boundary Checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("logic_mode", ["product", "lukasiewicz", "godel"])
def test_phase3_fuzzy_finite_ho_quantifiers_across_tnorms(logic_mode: str):
    df_vals = pd.DataFrame({
        "id": [1.0, 2.0, 3.0],
        "x": [-1.5, 0.2, 2.0],
    })
    sql = f"""
    CONFIG {{ logic_mode = '{logic_mode}' }}
    WITH
        DEFINE PREDICATE F1(v FLOAT) AS (sigmoid(v)),
        DEFINE PREDICATE F2(v FLOAT) AS (sigmoid(2.0 * v - 0.5)),
        DEFINE PREDICATE F3(v FLOAT) AS (sigmoid(0.5 * v + 0.3))
    SELECT id,
           FOR ALL P IN (F1, F2, F3) : (P(x)) AS ho_all,
           THERE EXISTS P IN (F1, F2, F3) : (P(x)) AS ho_ex
    FROM Vals
    """
    assert ul.parse_sql(sql) is not None
    conn = db.connect(":memory:")
    conn.register("Vals", df_vals)
    cur = conn.cursor()
    cur.execute(sql)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    x = df_vals["x"].to_numpy(dtype=np.float64)
    v1 = 1.0 / (1.0 + np.exp(-x))
    v2 = 1.0 / (1.0 + np.exp(-(2.0 * x - 0.5)))
    v3 = 1.0 / (1.0 + np.exp(-(0.5 * x + 0.3)))

    if logic_mode == "product":
        exp_all = v1 * v2 * v3
        or12 = v1 + v2 - v1 * v2
        exp_ex = or12 + v3 - or12 * v3
    elif logic_mode == "lukasiewicz":
        and12 = np.maximum(0.0, v1 + v2 - 1.0)
        exp_all = np.maximum(0.0, and12 + v3 - 1.0)
        or12 = np.minimum(1.0, v1 + v2)
        exp_ex = np.minimum(1.0, or12 + v3)
    else:  # godel
        exp_all = np.minimum(np.minimum(v1, v2), v3)
        exp_ex = np.maximum(np.maximum(v1, v2), v3)

    np.testing.assert_allclose(out["ho_all"].to_numpy(dtype=np.float64), exp_all, atol=1e-5)
    np.testing.assert_allclose(out["ho_ex"].to_numpy(dtype=np.float64), exp_ex, atol=1e-5)


def test_phase3_fuzzy_finite_ho_quantifier_guard03_crisp_boundary():
    bad_sql = """
    DEFINE PREDICATE FuzzyHigh(v FLOAT) AS (v IS high);
    DEFINE PREDICATE FuzzyWarm(v FLOAT) AS (v IS warm);
    SELECT id FROM Vals WHERE FOR ALL P IN (FuzzyHigh, FuzzyWarm) : (P(x))
    """
    with pytest.raises(UrsinasCompilerError, match="FUZZY -> BOOL"):
        validate_fol_guards(sqlglot.parse_one(bad_sql, read=UrsinaSQL), query_str=bad_sql)

    ok_soft = """
    DEFINE PREDICATE FuzzyHigh(v FLOAT) AS (v IS high);
    DEFINE PREDICATE FuzzyWarm(v FLOAT) AS (v IS warm);
    SELECT id FROM Vals SOFT WHERE FOR ALL P IN (FuzzyHigh, FuzzyWarm) : (P(x))
    """
    validate_fol_guards(sqlglot.parse_one(ok_soft, read=UrsinaSQL), query_str=ok_soft)

    ok_cast = """
    DEFINE PREDICATE FuzzyHigh(v FLOAT) AS (v IS high);
    DEFINE PREDICATE FuzzyWarm(v FLOAT) AS (v IS warm);
    SELECT id FROM Vals WHERE CAST(FOR ALL P IN (FuzzyHigh, FuzzyWarm) : (P(x)) AS BOOL AT 0.5)
    """
    validate_fol_guards(sqlglot.parse_one(ok_cast, read=UrsinaSQL), query_str=ok_cast)


# ---------------------------------------------------------------------------
# 3. Combined First-Order + Higher-Order Quantifier Alternation (Both Nestings)
# ---------------------------------------------------------------------------
def test_phase3_combined_fo_and_ho_quantifier_nesting():
    df_depts = pd.DataFrame({"id": [10.0, 20.0, 30.0]})  # dept 30 has 0 employees -> vacuous True
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "dept_id": [10.0, 10.0, 20.0, 20.0],
        "age": [25.0, 32.0, 40.0, 16.0],      # emp 4 in dept 20 fails IsAdult
        "salary": [60000.0, 70000.0, 80000.0, 55000.0],
    })
    df_nodes = pd.DataFrame({
        "id": [101.0, 102.0, 103.0],
        "is_exec": [1.0, 0.0, 1.0],
    })
    df_mgr = pd.DataFrame({"src": [1.0, 2.0], "dst": [102.0, 101.0]})
    df_mentor = pd.DataFrame({"src": [3.0, 4.0], "dst": [103.0, 102.0]})

    # 3a. FO-over-HO: every employee in dept d satisfies ALL predicates in (IsAdultSal, IsValidSal)
    sql_fo_over_ho = """
    DEFINE PREDICATE IsAdultSal(a FLOAT, s FLOAT) AS (a >= 18.0);
    DEFINE PREDICATE IsValidSal(a FLOAT, s FLOAT) AS (s >= 50000.0);
    SELECT d.id AS did,
           FOR ALL (
               Employees e ON e.dept_id = d.id :
               FOR ALL (PREDICATE P IN (IsAdultSal, IsValidSal) : P(e.age, e.salary))
           ) AS dept_all_ok
    FROM Depts d
    """
    assert ul.parse_sql(sql_fo_over_ho) is not None
    conn1 = db.connect(":memory:")
    conn1.register("Depts", df_depts)
    conn1.register("Employees", df_emp)
    cur1 = conn1.cursor()
    cur1.execute(sql_fo_over_ho)
    _assert_sec2_clean(cur1.get_sql_code())
    out1 = cur1.to_pandas().sort_values("did")
    conn1.close()

    # Dept 10: all ok (True); Dept 20: emp 4 age=16 (False); Dept 30: empty vacuous True
    assert [bool(v) for v in out1["dept_all_ok"].tolist()] == [True, False, True]

    # 3b. HO-over-FO: exists R in (DirectMgr, Mentor) such that exists exec node n with R(e.id, n.id)
    sql_ho_over_fo = """
    DEFINE RELATION DirectMgr(src FLOAT, dst FLOAT) AS (SELECT src, dst FROM MgrEdges);
    DEFINE RELATION Mentor(src FLOAT, dst FLOAT) AS (SELECT src, dst FROM MentorEdges);
    SELECT e.id AS eid,
           THERE EXISTS (
               RELATION R IN (DirectMgr, Mentor) :
               THERE EXISTS (Nodes n CROSS_OK : R(e.id, n.id) AND n.is_exec = 1.0)
           ) AS has_exec_link
    FROM Employees e
    """
    assert ul.parse_sql(sql_ho_over_fo) is not None
    conn2 = db.connect(":memory:")
    conn2.register("Employees", df_emp)
    conn2.register("Nodes", df_nodes)
    conn2.register("MgrEdges", df_mgr)
    conn2.register("MentorEdges", df_mentor)
    cur2 = conn2.cursor()
    cur2.execute(sql_ho_over_fo)
    _assert_sec2_clean(cur2.get_sql_code())
    out2 = cur2.to_pandas().sort_values("eid")
    conn2.close()

    # Emp 1 -> (Mgr->102 non-exec) -> False; Emp 2 -> (Mgr->101 exec) -> True
    # Emp 3 -> (Mentor->103 exec) -> True; Emp 4 -> (Mentor->102 non-exec) -> False
    assert [bool(v) for v in out2["has_exec_link"].tolist()] == [False, True, True, False]


# ---------------------------------------------------------------------------
# 4. End-to-End Neuro-Symbolic HOL Capstone vs Architecture-Equivalent PyTorch
# ---------------------------------------------------------------------------
def _make_hol_owl2_kg_split(seed: int = 11):
    """Build deterministic 24-train / 12-test OWL 2 Family KG (partial Mother/Father labels, zero Parent labels)."""
    rng = np.random.default_rng(seed)

    def _build_partition(n_per_role: int, id_offset: int):
        n = 3 * n_per_role
        y_mother = np.array([1] * n_per_role + [0] * (2 * n_per_role), dtype=np.float32)
        y_father = np.array([0] * n_per_role + [1] * n_per_role + [0] * n_per_role, dtype=np.float32)
        y_parent = np.maximum(y_mother, y_father)

        c1 = np.where(y_mother > 0.5, 1.0, -1.0) + rng.normal(0.0, 0.15, size=n)
        c2 = np.where(y_father > 0.5, 1.0, -1.0) + rng.normal(0.0, 0.15, size=n)
        c3 = np.where(y_parent > 0.5, 1.0, -1.0) + rng.normal(0.0, 0.12, size=n)

        obs_mask_m = np.array([(1.0 if (i % 2 == 0) else 0.0) for i in range(n)], dtype=np.float32)
        obs_mask_f = np.array([(1.0 if (i % 2 == 0) else 0.0) for i in range(n)], dtype=np.float32)

        ids = np.arange(id_offset, id_offset + n, dtype=np.float32)
        abox_df = pd.DataFrame({
            "id": ids,
            "c1": c1.astype(np.float32),
            "c2": c2.astype(np.float32),
            "c3": c3.astype(np.float32),
            "obs_m": (y_mother * obs_mask_m).astype(np.float32),
            "obs_f": (y_father * obs_mask_f).astype(np.float32),
            "mask_m": obs_mask_m,
            "mask_f": obs_mask_f,
        })
        parent_ids = ids[y_parent > 0.5]
        child_ids = ids[y_parent < 0.5]
        edge_rows = [
            {"parent_id": float(pid), "child_id": float(child_ids[idx % len(child_ids)]), "valid": 1.0}
            for idx, pid in enumerate(parent_ids)
        ]
        return abox_df, pd.DataFrame(edge_rows), y_mother, y_father, y_parent

    return _build_partition(8, 0), _build_partition(4, 100)


class _PyTorchHOLCapstoneRef(nn.Module):
    """Architecture-equivalent PyTorch baseline implementing the exact same HOL rule-family loss."""

    def __init__(self):
        super().__init__()
        self.wm1 = nn.Parameter(torch.zeros(1))
        self.wm2 = nn.Parameter(torch.zeros(1))
        self.wm3 = nn.Parameter(torch.zeros(1))
        self.bm = nn.Parameter(torch.zeros(1))

        self.wf1 = nn.Parameter(torch.zeros(1))
        self.wf2 = nn.Parameter(torch.zeros(1))
        self.wf3 = nn.Parameter(torch.zeros(1))
        self.bf = nn.Parameter(torch.zeros(1))

        self.wp1 = nn.Parameter(torch.zeros(1))
        self.wp2 = nn.Parameter(torch.zeros(1))
        self.wp3 = nn.Parameter(torch.zeros(1))
        self.bp = nn.Parameter(torch.zeros(1))

    def predict(self, c1: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor):
        pm = torch.sigmoid(c1 * self.wm1 + c2 * self.wm2 + c3 * self.wm3 + self.bm)
        pf = torch.sigmoid(c1 * self.wf1 + c2 * self.wf2 + c3 * self.wf3 + self.bf)
        pp = torch.sigmoid(c1 * self.wp1 + c2 * self.wp2 + c3 * self.wp3 + self.bp)
        return pm, pf, pp


@doc_example(
    id="hol.flagship.neurosymbolic_owl2_capstone",
    layer="layer3_hol",
    section="reference/hol",
    title="Flagship HOL Capstone: Differentiable OWL 2 Meta-Axiom Rule Families",
    order=40,
    grammar_rules=["hol_for_all_expr", "define_function_stmt", "lambda_expr"],
    symbols=["connect"],
    summary="Parameterize OWL 2 SubClass/Disjoint meta-axioms in HOL and optimize jointly with FOL TBox losses.",
)
def test_phase3_neurosymbolic_hol_owl2_capstone_vs_pytorch():
    """Differentiable HOL meta-axiom rule-family training reaches >= 0.95 ROC-AUC and PyTorch parity."""
    (tr_abox, tr_hc, _, _, _), (te_abox, _, te_m, te_f, te_p) = _make_hol_owl2_kg_split(seed=11)

    # --8<-- [start:sql]
    sql_train = """
    CONFIG {
        model_mode = 'train',
        loss_id = ['sup_loss', 'tbox_loss'],
        logic_mode = 'product',
        quantifier_mode = 'pmean',
        quantifier_p = 2.0,
        optimizer = 'adam',
        lr = 0.2,
        epochs = 180,
        compile_model = False,
        auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1, init='zeros') wm1,
        Optimized Tensor(1, init='zeros') wm2,
        Optimized Tensor(1, init='zeros') wm3,
        Optimized Tensor(1, init='zeros') bm,
        Optimized Tensor(1, init='zeros') wf1,
        Optimized Tensor(1, init='zeros') wf2,
        Optimized Tensor(1, init='zeros') wf3,
        Optimized Tensor(1, init='zeros') bf,
        Optimized Tensor(1, init='zeros') wp1,
        Optimized Tensor(1, init='zeros') wp2,
        Optimized Tensor(1, init='zeros') wp3,
        Optimized Tensor(1, init='zeros') bp
    ),
    DEFINE PREDICATE IsMother(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * p.wm1 + x2 * p.wm2 + x3 * p.wm3 + p.bm)),
    DEFINE PREDICATE IsFather(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * p.wf1 + x2 * p.wf2 + x3 * p.wf3 + p.bf)),
    DEFINE PREDICATE IsParent(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * p.wp1 + x2 * p.wp2 + x3 * p.wp3 + p.bp)),
    DEFINE FUNCTION SubClassAxiom(
        sub PREDICATE(FLOAT, FLOAT, FLOAT),
        sup PREDICATE(FLOAT, FLOAT, FLOAT)
    ) RETURNS FUNCTION(FLOAT, FLOAT, FLOAT) RETURNS FUZZY AS (
        LAMBDA (c1 FLOAT, c2 FLOAT, c3 FLOAT) -> (sub(c1, c2, c3) IMPLIES sup(c1, c2, c3))
    ),
    DEFINE FUNCTION DisjointAxiom(
        cA PREDICATE(FLOAT, FLOAT, FLOAT),
        cB PREDICATE(FLOAT, FLOAT, FLOAT)
    ) RETURNS FUNCTION(FLOAT, FLOAT, FLOAT) RETURNS FUZZY AS (
        LAMBDA (c1 FLOAT, c2 FLOAT, c3 FLOAT) -> NOT (cA(c1, c2, c3) AND cB(c1, c2, c3))
    ),
    LET AxMotherSubParent = SubClassAxiom(IsMother, IsParent),
    LET AxFatherSubParent = SubClassAxiom(IsFather, IsParent),
    LET AxDisjointMF = DisjointAxiom(IsMother, IsFather),
    DEFINE FUNCTION EvalRuleFamily(c1 FLOAT, c2 FLOAT, c3 FLOAT) RETURNS FUZZY AS (
        FOR ALL Ax IN (AxMotherSubParent, AxFatherSubParent, AxDisjointMF) : (Ax(c1, c2, c3))
    ),
    sup_loss AS (
        SELECT
            mean(
                a.mask_m * (CAST(IsMother(a.c1, a.c2, a.c3) AS FLOAT) - a.obs_m) * (CAST(IsMother(a.c1, a.c2, a.c3) AS FLOAT) - a.obs_m)
                + a.mask_f * (CAST(IsFather(a.c1, a.c2, a.c3) AS FLOAT) - a.obs_f) * (CAST(IsFather(a.c1, a.c2, a.c3) AS FLOAT) - a.obs_f)
            ) AS sup_loss
        FROM abox a
    ),
    tbox_axioms AS (
        SELECT
            FOR ALL (EvalRuleFamily(a.c1, a.c2, a.c3) USING abox a CROSS_OK) AS hol_family_sat,
            FOR ALL ((THERE EXISTS (hc.valid > 0.5 USING HasChild hc ON hc.parent_id = a.id) IMPLIES IsParent(a.c1, a.c2, a.c3)) USING abox a CROSS_OK) AS ax_has_child_pos,
            FOR ALL (((NOT THERE EXISTS (hc.valid > 0.5 USING HasChild hc ON hc.parent_id = a.id)) IMPLIES NOT IsParent(a.c1, a.c2, a.c3)) USING abox a CROSS_OK) AS ax_no_child_neg
        FROM abox a
    ),
    tbox_loss AS (
        SELECT
            mean(
                (1.0 - CAST(tbox_axioms.hol_family_sat AS FLOAT)) * (1.0 - CAST(tbox_axioms.hol_family_sat AS FLOAT))
                + (1.0 - CAST(tbox_axioms.ax_has_child_pos AS FLOAT)) * (1.0 - CAST(tbox_axioms.ax_has_child_pos AS FLOAT))
                + (1.0 - CAST(tbox_axioms.ax_no_child_neg AS FLOAT)) * (1.0 - CAST(tbox_axioms.ax_no_child_neg AS FLOAT))
            ) AS tbox_loss
        FROM tbox_axioms
    )
    SELECT a.id AS id, IsParent(a.c1, a.c2, a.c3) AS p_parent FROM abox a
    """
    # --8<-- [end:sql]
    assert ul.parse_sql(sql_train) is not None
    torch.manual_seed(11)
    conn = db.connect(":memory:")
    conn.register("abox", tr_abox)
    conn.register("HasChild", tr_hc)
    cur = conn.cursor()
    cur.execute(sql_train)
    _assert_sec2_clean(cur.get_sql_code())

    model = cur.get_dataframe()
    assert model.loss_history[-1] < model.loss_history[0] * 0.15

    params_map = dict(model.named_parameters())

    def _p(suffix: str) -> float:
        t = params_map.get(f"p.{suffix}")
        if t is None:
            t = next(v for k, v in params_map.items() if k.endswith(suffix))
        return float(t.detach().reshape(-1)[0].item())

    conn.close()

    # Evaluate learned predicates & full HOL rule-family satisfaction on unseen test set
    sql_eval = f"""
    CONFIG {{ logic_mode = 'product', quantifier_mode = 'pmean', quantifier_p = 2.0 }}
    WITH
        DEFINE PREDICATE TestMother(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * ({_p('wm1'):.6f}) + x2 * ({_p('wm2'):.6f}) + x3 * ({_p('wm3'):.6f}) + ({_p('bm'):.6f}))),
        DEFINE PREDICATE TestFather(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * ({_p('wf1'):.6f}) + x2 * ({_p('wf2'):.6f}) + x3 * ({_p('wf3'):.6f}) + ({_p('bf'):.6f}))),
        DEFINE PREDICATE TestParent(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * ({_p('wp1'):.6f}) + x2 * ({_p('wp2'):.6f}) + x3 * ({_p('wp3'):.6f}) + ({_p('bp'):.6f}))),
        DEFINE FUNCTION SubClassAxiom(sub PREDICATE(FLOAT, FLOAT, FLOAT), sup PREDICATE(FLOAT, FLOAT, FLOAT)) RETURNS FUNCTION(FLOAT, FLOAT, FLOAT) RETURNS FUZZY AS (
            LAMBDA (c1 FLOAT, c2 FLOAT, c3 FLOAT) -> (sub(c1, c2, c3) IMPLIES sup(c1, c2, c3))
        ),
        DEFINE FUNCTION DisjointAxiom(cA PREDICATE(FLOAT, FLOAT, FLOAT), cB PREDICATE(FLOAT, FLOAT, FLOAT)) RETURNS FUNCTION(FLOAT, FLOAT, FLOAT) RETURNS FUZZY AS (
            LAMBDA (c1 FLOAT, c2 FLOAT, c3 FLOAT) -> NOT (cA(c1, c2, c3) AND cB(c1, c2, c3))
        ),
        LET Ax1 = SubClassAxiom(TestMother, TestParent),
        LET Ax2 = SubClassAxiom(TestFather, TestParent),
        LET Ax3 = DisjointAxiom(TestMother, TestFather)
    SELECT
        a.id AS id,
        TestMother(a.c1, a.c2, a.c3)::FUZZY AS prob_m,
        TestFather(a.c1, a.c2, a.c3)::FUZZY AS prob_f,
        TestParent(a.c1, a.c2, a.c3)::FUZZY AS prob_p,
        TestParent(a.c1, a.c2, a.c3)::BOOL AT 0.5 AS pred_p,
        FOR ALL ((FOR ALL Ax IN (Ax1, Ax2, Ax3) : (Ax(a.c1, a.c2, a.c3))) USING abox a CROSS_OK) AS test_hol_family_sat
    FROM abox a
    """
    conn_ev = db.connect(":memory:")
    conn_ev.register("abox", te_abox)
    cur_ev = conn_ev.cursor()
    cur_ev.execute(sql_eval)
    _assert_sec2_clean(cur_ev.get_sql_code())
    ev_df = cur_ev.to_pandas()
    conn_ev.close()

    ursina_m_auc = float(roc_auc_score(te_m, ev_df["prob_m"].to_numpy(dtype=np.float32)))
    ursina_f_auc = float(roc_auc_score(te_f, ev_df["prob_f"].to_numpy(dtype=np.float32)))
    ursina_p_auc = float(roc_auc_score(te_p, ev_df["prob_p"].to_numpy(dtype=np.float32)))
    ursina_p_acc = float(accuracy_score(te_p, [int(bool(v)) for v in ev_df["pred_p"].tolist()]))

    assert ursina_m_auc >= 0.95
    assert ursina_f_auc >= 0.95
    assert ursina_p_auc >= 0.95
    assert ursina_p_acc >= 0.95
    assert float(ev_df["test_hol_family_sat"].iloc[0]) > 0.85

    # Architecture-equivalent PyTorch baseline
    torch.manual_seed(11)
    ref = _PyTorchHOLCapstoneRef()
    opt = torch.optim.Adam(ref.parameters(), lr=0.2)

    tr_c1 = torch.tensor(tr_abox["c1"].values)
    tr_c2 = torch.tensor(tr_abox["c2"].values)
    tr_c3 = torch.tensor(tr_abox["c3"].values)
    tr_om = torch.tensor(tr_abox["obs_m"].values)
    tr_of = torch.tensor(tr_abox["obs_f"].values)
    tr_mm = torch.tensor(tr_abox["mask_m"].values)
    tr_mf = torch.tensor(tr_abox["mask_f"].values)
    tr_has_child = torch.tensor([1.0 if uid in set(tr_hc["parent_id"].tolist()) else 0.0 for uid in tr_abox["id"].tolist()])
    oid = torch.zeros((len(tr_abox),), dtype=torch.long)

    for _ in range(180):
        opt.zero_grad()
        pm, pf, pp = ref.predict(tr_c1, tr_c2, tr_c3)
        sup_loss = torch.mean(tr_mm * (pm - tr_om) ** 2 + tr_mf * (pf - tr_of) ** 2)
        ax1 = fol_implies(pm, pp, "product")
        ax2 = fol_implies(pf, pp, "product")
        ax3 = fol_not(fol_and(pm, pf, "product"), "product")
        fam = fol_and(fol_and(ax1, ax2, "product"), ax3, "product")
        fam_sat = fol_quant_agg_tensor(1, oid, fam, "ALL", True, "pmean", 2.0)
        ax_hc = fol_quant_agg_tensor(1, oid, fol_implies(tr_has_child, pp, "product"), "ALL", True, "pmean", 2.0)
        ax_nc = fol_quant_agg_tensor(1, oid, fol_implies(1.0 - tr_has_child, fol_not(pp, "product"), "product"), "ALL", True, "pmean", 2.0)
        tbox_loss = (1.0 - fam_sat) ** 2 + (1.0 - ax_hc) ** 2 + (1.0 - ax_nc) ** 2
        (sup_loss + tbox_loss).backward()
        opt.step()

    with torch.no_grad():
        _, _, ref_pp = ref.predict(
            torch.tensor(te_abox["c1"].values),
            torch.tensor(te_abox["c2"].values),
            torch.tensor(te_abox["c3"].values),
        )
        pt_p_auc = float(roc_auc_score(te_p, ref_pp.cpu().numpy()))

    assert abs(ursina_p_auc - pt_p_auc) <= 0.05


# ---------------------------------------------------------------------------
# 5. Lowering Hygiene & Grammar Zero-Drift Verification
# ---------------------------------------------------------------------------
def test_phase3_hol_lowering_hygiene_and_grammar_sync():
    sql = """
    DEFINE TYPE Score AS FLOAT;
    DEFINE FUNCTION IsPos(x Score) RETURNS BOOL AS (x > 0.0);
    DEFINE FUNCTION BelowCap(x Score) RETURNS BOOL AS (x < 100.0);
    SELECT id FROM T WHERE FOR ALL P IN (IsPos, BelowCap, LAMBDA (v) -> v != 5.0) : (P(val))
    """
    ast = sqlglot.parse_one(sql, read=UrsinaSQL)
    lowered, _ = lower_hol_with_metadata(ast, query_str=sql)
    assert not any(
        isinstance(
            n,
            (
                DefineType,
                DefineFunction,
                LambdaExpr,
                LambdaCall,
                ForAllFamily,
                ThereExistsFamily,
            ),
        )
        for n in lowered.walk()
    )

    root = Path(__file__).resolve().parents[2]
    root_hash = hashlib.sha256((root / "ursinasql.lark").read_bytes()).hexdigest()
    pkg_hash = hashlib.sha256((root / "ursina_sql" / "ursinasql.lark").read_bytes()).hexdigest()
    assert root_hash == pkg_hash
