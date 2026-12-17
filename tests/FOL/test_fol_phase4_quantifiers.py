"""Plan 43 Phase 4 Tests — Bottom-Up Quantifiers (`FOR ALL` / `THERE EXISTS`) & `BUG-03` (`EXISTS` / `ALL` / `ANY`)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
import pytest
import sqlglot
import torch

import ursina_sql.language as ul
import ursinas_dbapi as db
from ursina_sql.executor import URSINASQLContext, _validate_body_lines, _validate_generated_code
from ursina_sql.shape_inference import UrsinasCompilerError
from ursina_sql.ursinasqlv2 import UrsinaSQL
from ursina_torch.dataframe.core import DataFrame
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


@doc_example(
    id="fol.flagship.quantifiers_vacuous_truth",
    layer="layer2_fol",
    section="reference/fol",
    title="Flagship FOL: Crisp FOR ALL / THERE EXISTS & Vacuous Truth",
    order=10,
    grammar_rules=["for_all_expr", "there_exists_expr"],
    symbols=["connect"],
    summary="Correlated quantifiers with USING..ON, ON..:, string keys, and empty-set vacuous truth.",
)
def test_quantifiers_crisp_for_all_there_exists_and_vacuous_truth():
    """Classical FOR ALL / THERE EXISTS across USING..ON, ON..:, string keys, CROSS_OK, DEFINE DOMAIN, and empty sets."""
    students = pd.DataFrame({"id": [1.0, 2.0, 3.0, 4.0]})
    rapport = pd.DataFrame({
        "student_id": [1.0, 1.0, 2.0, 2.0, 3.0],
        "score": [70.0, 85.0, 90.0, 40.0, 55.0],
        # student 1: all >50 (70,85) -> T, exists <50 -> F
        # student 2: 90, 40 -> FOR ALL >50 = F, THERE EXISTS <50 = T
        # student 3: 55 -> FOR ALL >50 = T, THERE EXISTS <50 = F
        # student 4: 0 rows -> vacuous FOR ALL = T, THERE EXISTS = F
    })
    employees = pd.DataFrame({
        "id": [10.0, 20.0, 30.0],
        # Intentionally reversed alphabetical order vs Salaries to verify string-code alignment
        "dept": ["Sales", "Eng", "Research"],
        "salary": [95000.0, 110000.0, 80000.0],
    })
    salaries = pd.DataFrame({
        "dept": ["Eng", "Eng", "Sales"],
        "amount": [80000.0, 90000.0, 100000.0],
        # Research has 0 rows -> vacuous FOR ALL = T, THERE EXISTS = F
    })
    empty_projects = pd.DataFrame({"manager_id": pd.Series([], dtype="float64"), "budget": pd.Series([], dtype="float64")})

    # 1. USING..ON & ON..: projection + empty witness vacuous truth
    # --8<-- [start:sql]
    q_students = """
    SELECT
        s.id AS sid,
        FOR ALL (r.score > 50 USING Rapport r ON s.id = r.student_id) AS all_pass,
        THERE EXISTS (Rapport r ON s.id = r.student_id : r.score < 50) AS has_fail
    FROM Students s
    """
    # --8<-- [end:sql]
    ul.parse_sql(q_students)
    conn = db.connect(":memory:")
    conn.register("Students", students)
    conn.register("Rapport", rapport)
    cur = conn.cursor()
    cur.execute(q_students)
    _assert_sec2_clean(cur.get_sql_code())
    pdf = cur.to_pandas()
    assert pdf["sid"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert [bool(x) for x in pdf["all_pass"].tolist()] == [True, False, True, True]
    assert [bool(x) for x in pdf["has_fail"].tolist()] == [False, True, False, False]

    # 2. String join key alignment (Employees.dept vs Salaries.dept) + empty inner group
    q_emp_str = """
    SELECT
        e.id AS eid,
        FOR ALL (Salaries sal ON sal.dept = e.dept : sal.amount < e.salary) AS dominates_all,
        THERE EXISTS (sal.amount > e.salary USING Salaries sal ON sal.dept = e.dept) AS beat_by_any
    FROM Employees e
    """
    ul.parse_sql(q_emp_str)
    conn2 = db.connect(":memory:")
    conn2.register("Employees", employees)
    conn2.register("Salaries", salaries)
    conn2.register("EmptyProjects", empty_projects)
    cur2 = conn2.cursor()
    cur2.execute(q_emp_str)
    _assert_sec2_clean(cur2.get_sql_code())
    pdf2 = cur2.to_pandas()
    # 10 (Sales, 95k) vs [100k] -> dominates_all=False, beat_by_any=True
    # 20 (Eng, 110k) vs [80k, 90k] -> dominates_all=True, beat_by_any=False
    # 30 (Research, 80k) vs [] -> vacuous dominates_all=True, beat_by_any=False
    assert [bool(x) for x in pdf2["dominates_all"].tolist()] == [False, True, True]
    assert [bool(x) for x in pdf2["beat_by_any"].tolist()] == [True, False, False]

    # 3. Completely empty inner table vacuous truth
    q_empty_tbl = """
    SELECT
        e.id AS eid,
        FOR ALL (p.budget > 10000 USING EmptyProjects p ON p.manager_id = e.id) AS vac_all,
        THERE EXISTS (p.budget > 10000 USING EmptyProjects p ON p.manager_id = e.id) AS vac_exists
    FROM Employees e
    """
    ul.parse_sql(q_empty_tbl)
    cur2.execute(q_empty_tbl)
    _assert_sec2_clean(cur2.get_sql_code())
    pdf_empty = cur2.to_pandas()
    assert [bool(x) for x in pdf_empty["vac_all"].tolist()] == [True, True, True]
    assert [bool(x) for x in pdf_empty["vac_exists"].tolist()] == [False, False, False]

    # 4. CROSS_OK & DEFINE DOMAIN global quantifiers (both O(M) fast path)
    q_global = """
    WITH DEFINE DOMAIN HighPayEmp AS (SELECT id, salary FROM Employees WHERE salary >= 90000)
    SELECT
        e.id AS eid,
        FOR ALL (hp.salary >= 95000 USING HighPayEmp hp CROSS_OK) AS hp_min95k,
        THERE EXISTS (s.amount >= 100000 USING Salaries s CROSS_OK) AS has_100k
    FROM Employees e
    """
    ul.parse_sql(q_global)
    cur2.execute(q_global)
    _assert_sec2_clean(cur2.get_sql_code())
    pdf_glob = cur2.to_pandas()
    assert [bool(x) for x in pdf_glob["hp_min95k"].tolist()] == [True, True, True]
    assert [bool(x) for x in pdf_glob["has_100k"].tolist()] == [True, True, True]


def test_nested_quantifier_alternation_and_multilevel_correlation():
    """Nested FOR ALL / THERE EXISTS alternation with 3-level outer correlation and WHERE+projection alignment."""
    students = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "pass_thr": [60.0, 70.0, 50.0, 60.0],
        "active": [1.0, 1.0, 1.0, 0.0],
    })
    courses = pd.DataFrame({
        "cid": [101.0, 102.0, 201.0, 202.0, 301.0],
        "student_id": [1.0, 1.0, 2.0, 2.0, 3.0],
        # student 1: courses 101 (scores 70,80 >= 60 -> ALL pass) & 102 (score 50 < 60 -> FAIL)
        #   => FOR ALL c THERE EXISTS a pass? 101 yes (70>=60), 102 no (50<60) -> False
        #   => THERE EXISTS c FOR ALL a pass? 101 yes (both 70,80>=60) -> True
        #   => FOR ALL c FOR ALL a pass? False
        # student 2 (thr=70): courses 201 (75,85 -> ALL>=70), 202 (72 -> ALL>=70)
        #   => ALL/ALL = True, ALL/EXISTS = True, EXISTS/ALL = True
        # student 3 (thr=50): course 301 has 0 assignments!
        #   => vacuously FOR ALL a (a.score>=50) is True, THERE EXISTS a is False!
    })
    assignments = pd.DataFrame({
        "course_id": [101.0, 101.0, 102.0, 201.0, 201.0, 202.0],
        "score": [70.0, 80.0, 50.0, 75.0, 85.0, 72.0],
    })

    query = """
    SELECT
        s.id AS sid,
        FOR ALL (Courses c ON c.student_id = s.id : THERE EXISTS (Assignments a ON a.course_id = c.cid : a.score >= s.pass_thr)) AS all_c_some_a,
        THERE EXISTS (Courses c ON c.student_id = s.id : FOR ALL (Assignments a ON a.course_id = c.cid : a.score >= s.pass_thr)) AS some_c_all_a,
        FOR ALL (Courses c ON c.student_id = s.id : FOR ALL (Assignments a ON a.course_id = c.cid : a.score >= s.pass_thr)) AS all_c_all_a,
        FOR ALL (Courses c ON c.student_id = s.id : c.cid > 0) AND THERE EXISTS (Courses c ON c.student_id = s.id : c.cid >= 100) AS sibling_ok
    FROM Students s
    WHERE s.active = 1
    """
    ul.parse_sql(query)
    conn = db.connect(":memory:")
    conn.register("Students", students)
    conn.register("Courses", courses)
    conn.register("Assignments", assignments)
    cur = conn.cursor()
    cur.execute(query)
    _assert_sec2_clean(cur.get_sql_code())
    pdf = cur.to_pandas()

    # Exact Python oracle on active students (1, 2, 3)
    expected = []
    for _, srow in students[students["active"] == 1].iterrows():
        sid, thr = srow["id"], srow["pass_thr"]
        sc = courses[courses["student_id"] == sid]["cid"].tolist()
        all_c_some_a = all(
            any(arow["score"] >= thr for _, arow in assignments[assignments["course_id"] == cid].iterrows())
            for cid in sc
        )
        some_c_all_a = any(
            all(arow["score"] >= thr for _, arow in assignments[assignments["course_id"] == cid].iterrows())
            for cid in sc
        )
        all_c_all_a = all(
            all(arow["score"] >= thr for _, arow in assignments[assignments["course_id"] == cid].iterrows())
            for cid in sc
        )
        sibling_ok = all(cid > 0 for cid in sc) and any(cid >= 100 for cid in sc)
        expected.append((sid, all_c_some_a, some_c_all_a, all_c_all_a, sibling_ok))

    assert pdf["sid"].tolist() == [1.0, 2.0, 3.0, 0.0]
    active_pdf = pdf[pdf["sid"] > 0.0]
    assert active_pdf["sid"].tolist() == [x[0] for x in expected]
    assert [bool(v) for v in active_pdf["all_c_some_a"].tolist()] == [x[1] for x in expected]
    assert [bool(v) for v in active_pdf["some_c_all_a"].tolist()] == [x[2] for x in expected]
    assert [bool(v) for v in active_pdf["all_c_all_a"].tolist()] == [x[3] for x in expected]
    assert [bool(v) for v in active_pdf["sibling_ok"].tolist()] == [x[4] for x in expected]


@pytest.mark.parametrize("qmode", ["pmean", "lse", "prob_sum"])
def test_demorgan_duality_crisp_and_all_fuzzy_modes(qmode: str):
    """Enforce De Morgan quantifier duality NOT(FOR ALL P) == THERE EXISTS(NOT P) across crisp BOOL & FUZZY modes."""
    ctx = URSINASQLContext()
    s_df = DataFrame(data={"id": torch.tensor([[1.0], [2.0], [3.0]])}, ctx=ctx.ctx)
    r_df = DataFrame(
        data={
            "student_id": torch.tensor([[1.0], [1.0], [2.0], [2.0]]),
            "deg": torch.tensor([[0.9], [0.3], [0.8], [0.7]]),
            # student 3 has 0 rows -> vacuous FOR ALL = 1.0, THERE EXISTS = 0.0
        },
        ctx=ctx.ctx,
    )
    r_df.metadata.setdefault("original_dtypes", {})["deg"] = "FUZZYMV"
    ctx.data_frames["Students"] = s_df
    ctx.data_frames["Rapport"] = r_df
    conn = ctx.connect()

    # 1. Fuzzy De Morgan duality: (1 - FOR ALL(deg)) == THERE EXISTS(NOT deg)
    q_fuzzy = f"""
    CONFIG {{ logic_mode = 'product', quantifier_mode = '{qmode}', quantifier_p = 2.0, quantifier_tau = 0.2 }}
    SELECT
        s.id AS sid,
        FOR ALL (r.deg USING Rapport r ON s.id = r.student_id) AS fa,
        THERE EXISTS (r.deg USING Rapport r ON s.id = r.student_id) AS te,
        NOT FOR ALL (r.deg USING Rapport r ON s.id = r.student_id) AS neg_fa,
        THERE EXISTS (NOT r.deg USING Rapport r ON s.id = r.student_id) AS te_neg,
        NOT THERE EXISTS (r.deg USING Rapport r ON s.id = r.student_id) AS neg_te,
        FOR ALL (NOT r.deg USING Rapport r ON s.id = r.student_id) AS fa_neg
    FROM Students s
    """
    res = conn.execute(q_fuzzy)
    _assert_sec2_clean(res.get_sql_code())
    t = res.fetchdf().to_tensor()
    fa, te, neg_fa, te_neg, neg_te, fa_neg = t[:, 1], t[:, 2], t[:, 3], t[:, 4], t[:, 5], t[:, 6]

    assert torch.allclose(neg_fa, te_neg, atol=1e-5)
    assert torch.allclose(neg_te, fa_neg, atol=1e-5)
    # Row 3 (student_id = 3.0) has 0 witnesses -> exact vacuous truth
    assert abs(float(fa[2].item()) - 1.0) < 1e-6
    assert abs(float(te[2].item()) - 0.0) < 1e-6

    # 2. Crisp Boolean De Morgan duality
    if qmode == "pmean":
        q_crisp = """
        SELECT
            s.id AS sid,
            NOT FOR ALL (r.deg > 0.5 USING Rapport r ON s.id = r.student_id) AS neg_fa,
            THERE EXISTS (NOT (r.deg > 0.5) USING Rapport r ON s.id = r.student_id) AS te_neg,
            NOT THERE EXISTS (r.deg > 0.5 USING Rapport r ON s.id = r.student_id) AS neg_te,
            FOR ALL (NOT (r.deg > 0.5) USING Rapport r ON s.id = r.student_id) AS fa_neg
        FROM Students s
        """
        res_c = conn.execute(q_crisp)
        tc = res_c.fetchdf().to_tensor()
        assert torch.equal(tc[:, 1].bool(), tc[:, 2].bool())
        assert torch.equal(tc[:, 3].bool(), tc[:, 4].bool())
        # Student 3: FOR ALL = True -> NOT FOR ALL = False; THERE EXISTS(NOT) = False
        assert bool(tc[2, 1].item()) is False
        assert bool(tc[2, 3].item()) is True


def test_bug03_correlated_exists_all_any_subqueries():
    """BUG-03 full closure: standard SQL EXISTS / NOT EXISTS / > ALL / > ANY lowered with exact domain semantics."""
    employees = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "dept": [10.0, 10.0, 20.0, 30.0],
        "salary": [100.0, 75.0, 50.0, 60.0],
    })
    salaries = pd.DataFrame({
        "dept": [10.0, 10.0, 10.0, 20.0],
        "amount": [80.0, 90.0, 999.0, 60.0],
        "active": [1.0, 1.0, 0.0, 1.0],
        # dept 10 active: [80, 90]; inactive 999 MUST NOT affect > ALL or > ANY!
        # dept 20 active: [60] -> emp 3 (50) fails both > ALL and > ANY
        # dept 30 active: [] -> emp 4 (60) vacuously passes > ALL, fails > ANY
    })
    projects = pd.DataFrame({
        "manager_id": [1.0, 3.0],
        "budget": [5000.0, 20000.0],
    })

    query = """
    SELECT
        e.id AS eid,
        EXISTS (SELECT 1 FROM Projects p WHERE p.manager_id = e.id AND p.budget >= 10000) AS has_big_proj,
        NOT EXISTS (SELECT 1 FROM Projects p WHERE p.manager_id = e.id) AS no_proj,
        e.salary > ALL (SELECT s.amount FROM Salaries s WHERE s.dept = e.dept AND s.active = 1) AS gt_all_active,
        e.salary > ANY (SELECT s.amount FROM Salaries s WHERE s.dept = e.dept AND s.active = 1) AS gt_any_active
    FROM Employees e
    """
    ul.parse_sql(query)
    conn = db.connect(":memory:")
    conn.register("Employees", employees)
    conn.register("Salaries", salaries)
    conn.register("Projects", projects)
    cur = conn.cursor()
    cur.execute(query)
    _assert_sec2_clean(cur.get_sql_code())
    pdf = cur.to_pandas()

    assert pdf["eid"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert [bool(x) for x in pdf["has_big_proj"].tolist()] == [False, False, True, False]
    assert [bool(x) for x in pdf["no_proj"].tolist()] == [False, True, False, True]
    assert [bool(x) for x in pdf["gt_all_active"].tolist()] == [True, False, False, True]
    assert [bool(x) for x in pdf["gt_any_active"].tolist()] == [True, False, False, False]


@doc_example(
    id="fol.flagship.ltn_fuzzy_training",
    layer="layer2_fol",
    section="reference/fol",
    title="Flagship FOL: Differentiable Logic Tensor Network (LTN) Training",
    order=20,
    grammar_rules=["for_all_expr", "there_exists_expr", "implies_expr"],
    symbols=["connect"],
    summary="Train neural predicates purely from universal and existential fuzzy FOL axioms.",
)
def test_differentiable_ltn_fuzzy_fol_training_benchmark():
    """Train Optimized Tensor predicate solely from FOR ALL + THERE EXISTS + IMPLIES LTN losses."""
    torch.manual_seed(42)
    users = pd.DataFrame({
        "uid": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x": [-2.5, -1.5, -0.8, 0.8, 1.5, 2.5],
        # Rule ground truth: positive x users are clean VIPs; negative x users have bad transactions
        "is_vip": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    })
    tx = pd.DataFrame({
        "src": [1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "flagged": [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    })

    # Supervised SOLELY via universal & existential FOL rules (zero direct label MSE column)
    # --8<-- [start:sql]
    sql_train = """
    CONFIG {
        model_mode = 'train',
        loss_id = 'ltn_loss',
        logic_mode = 'product',
        quantifier_mode = 'pmean',
        quantifier_p = 2.0,
        optimizer = 'adam',
        lr = 0.4,
        epochs = 260,
        compile_model = False,
        auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1, init='zeros') w,
        Optimized Tensor(1, init='zeros') b
    ),
    DEFINE PREDICATE IsSafe(x FLOAT) AS (sigmoid(x * p.w + p.b)),
    axioms AS (
        SELECT
            FOR ALL (((u.is_vip > 0.5) IMPLIES IsSafe(u.x)) USING Users u CROSS_OK) AS ax_vip_safe,
            FOR ALL ((THERE EXISTS (t.flagged > 0.5 USING Tx t ON t.src = u.uid) IMPLIES NOT IsSafe(u.x)) USING Users u CROSS_OK) AS ax_bad_tx
        FROM Users u
    ),
    ltn_loss AS (
        SELECT mean(
            (1.0 - CAST(ax_vip_safe AS FLOAT)) * (1.0 - CAST(ax_vip_safe AS FLOAT))
            + (1.0 - CAST(ax_bad_tx AS FLOAT)) * (1.0 - CAST(ax_bad_tx AS FLOAT))
        ) AS ltn_loss
        FROM axioms
    )
    SELECT u.uid AS uid, IsSafe(u.x) AS safe_prob FROM Users u
    """
    # --8<-- [end:sql]
    ul.parse_sql(sql_train)
    conn = db.connect(":memory:")
    conn.register("Users", users)
    conn.register("Tx", tx)
    cur = conn.cursor()
    cur.execute(sql_train)
    _assert_sec2_clean(cur.get_sql_code())

    model = cur.get_dataframe()
    assert model.loss_history[-1] < model.loss_history[0] * 0.05
    assert model.loss_history[-1] < 0.005

    params_map = dict(model.named_parameters())
    w_param = params_map.get("p.w") if "p.w" in params_map else next(v for k, v in params_map.items() if k.endswith("w"))
    b_param = params_map.get("p.b") if "p.b" in params_map else next(v for k, v in params_map.items() if k.endswith("b"))
    w_learned = float(w_param.detach().reshape(-1)[0].item())
    b_learned = float(b_param.detach().reshape(-1)[0].item())
    assert w_learned > 1.5

    # Verify both soft axioms > 0.95 and discrete alpha-cut 100% accuracy on unseen test users
    test_users = pd.DataFrame({
        "uid": [10.0, 11.0, 12.0, 13.0],
        "x": [-3.0, -0.5, 0.5, 3.0],
        "expected_safe": [False, False, True, True],
    })
    sql_eval = f"""
    CONFIG {{ logic_mode = 'product', quantifier_mode = 'pmean', quantifier_p = 2.0 }}
    WITH DEFINE PREDICATE IsSafeTest(x FLOAT) AS (sigmoid(x * ({w_learned:.6f}) + ({b_learned:.6f}))),
    scores AS (
        SELECT
            tu.uid AS uid,
            IsSafeTest(tu.x)::BOOL AT 0.5 AS pred_safe,
            FOR ALL (((tu.x > 0) IMPLIES IsSafeTest(tu.x)) USING test_users tu CROSS_OK) AS soft_axiom
        FROM test_users tu
    )
    SELECT uid, pred_safe, soft_axiom FROM scores
    """
    conn_eval = db.connect(":memory:")
    conn_eval.register("test_users", test_users)
    cur_eval = conn_eval.cursor()
    cur_eval.execute(sql_eval)
    pdf_eval = cur_eval.to_pandas()
    assert [bool(v) for v in pdf_eval["pred_safe"].tolist()] == test_users["expected_safe"].tolist()
    assert float(pdf_eval["soft_axiom"].iloc[0]) > 0.95


def test_grammars_byte_identical_and_phase4_roundtrip():
    """Root and packaged .lark grammars remain byte-identical and EXISTS/ALL/ANY roundtrip losslessly."""
    root = Path(__file__).resolve().parents[2]
    g_root = (root / "ursinasql.lark").read_bytes()
    g_pkg = (root / "ursina_sql" / "ursinasql.lark").read_bytes()
    assert hashlib.sha256(g_root).hexdigest() == hashlib.sha256(g_pkg).hexdigest()

    queries = [
        "SELECT s.id FROM Students s WHERE EXISTS (SELECT 1 FROM Rapport r WHERE r.student_id = s.id AND r.score > 50)",
        "SELECT e.id FROM Employees e WHERE e.salary > ALL (SELECT s.amount FROM Salaries s WHERE s.dept = e.dept)",
        "SELECT e.id FROM Employees e WHERE e.salary > ANY (SELECT s.amount FROM Salaries s WHERE s.dept = e.dept)",
    ]
    for q in queries:
        ul.parse_sql(q)
        ast = sqlglot.parse_one(q, dialect=UrsinaSQL)
        regen = ast.sql(dialect=UrsinaSQL)
        ul.parse_sql(regen)
