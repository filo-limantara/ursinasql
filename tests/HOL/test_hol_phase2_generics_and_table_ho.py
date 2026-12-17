"""Plan 43b — HOL Phase 2 Tests: Parametric Generics (Monomorphization) & Higher-Order Table/Set Combinators."""

from __future__ import annotations

import hashlib
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
import pytest
import sqlglot

import ursinas_dbapi as db
import ursina_sql.language as ul
from ursina_sql.executor import _validate_body_lines, _validate_generated_code
from ursina_sql.fol_lowering import validate_fol_guards
from ursina_sql.hol_lowering import lower_hol_with_metadata
from ursina_sql.shape_inference import UrsinasCompilerError
from ursina_sql.ursinasqlv2 import DefineFunction, DefineType, UrsinaSQL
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
# 1. Parametric Generics & Static Monomorphization (DEFINE TYPE T & <A, B, C>)
# ---------------------------------------------------------------------------
def test_phase2_parametric_generics_and_monomorphization():
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "name": ["Alice", "Bob", "Carol", "Dave"],
        "salary": [45000.0, 72000.0, 58000.0, 32000.0],
    })
    df_proj = pd.DataFrame({
        "id": [101.0, 102.0],
        "manager_id": [2.0, 4.0],
    })

    # DEFINE TYPE T + IsElementOf + ApplyFunction + polymorphic Identity<T> across FLOAT & STRING
    sql_gen = """
    DEFINE TYPE T;
    DEFINE FUNCTION Identity<T>(x T) RETURNS T AS (x);
    DEFINE FUNCTION IsElementOf(element T, s FUNCTION(T) RETURNS BOOL) RETURNS BOOL AS (s(element));
    DEFINE FUNCTION ApplyFunction(f FUNCTION(T) RETURNS BOOL, value T) RETURNS BOOL AS (f(value));
    DEFINE PREDICATE SetOfManagers(eid FLOAT) AS (SELECT * FROM Projects WHERE Projects.manager_id = eid);
    DEFINE PREDICATE IsHigh(v FLOAT) AS (v > 50000.0);
    SELECT Identity(e.id) AS id,
           Identity(e.name) AS emp_name,
           IsElementOf(e.id, SetOfManagers) AS is_mgr,
           ApplyFunction(IsHigh, e.salary) AS high_pay
    FROM Employees e
    WHERE IsElementOf(e.id, SetOfManagers) AND ApplyFunction(IsHigh, e.salary)
    """
    assert ul.parse_sql(sql_gen) is not None
    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    conn.register("Projects", df_proj)
    cur = conn.cursor()
    cur.execute(sql_gen)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    # Only employee 2.0 ("Bob") is both a manager {2, 4} and high pay {2, 3}
    active = out[out["id"] > 0.0]
    np.testing.assert_allclose(active["id"].values, [2.0])
    assert list(active["emp_name"]) == ["Bob"]
    assert bool(active["is_mgr"].iloc[0]) is True
    assert bool(active["high_pay"].iloc[0]) is True

    # Compose<A, B, C> + nested Compose monomorphization
    sql_compose = """
    DEFINE FUNCTION Compose<A, B, C>(f FUNCTION(B) RETURNS C, g FUNCTION(A) RETURNS B) RETURNS FUNCTION(A) RETURNS C AS (
        LAMBDA (x A) -> f(g(x))
    );
    DEFINE FUNCTION Inc(x FLOAT) RETURNS FLOAT AS (x + 1.0);
    DEFINE FUNCTION Dbl(x FLOAT) RETURNS FLOAT AS (x * 2.0);
    SELECT e.id AS id,
           Compose(Dbl, Inc)(e.id) AS dbl_inc,
           Compose(Inc, Compose(Dbl, Inc))(e.id) AS inc_dbl_inc
    FROM Employees e
    """
    assert ul.parse_sql(sql_compose) is not None
    conn2 = db.connect(":memory:")
    conn2.register("Employees", df_emp)
    cur2 = conn2.cursor()
    cur2.execute(sql_compose)
    _assert_sec2_clean(cur2.get_sql_code())
    out2 = cur2.to_pandas()
    conn2.close()

    expected_dbl_inc = (df_emp["id"].values + 1.0) * 2.0
    expected_inc_dbl_inc = expected_dbl_inc + 1.0
    np.testing.assert_allclose(out2["dbl_inc"].values, expected_dbl_inc)
    np.testing.assert_allclose(out2["inc_dbl_inc"].values, expected_inc_dbl_inc)


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DEFINE FUNCTION SamePair<T>(a T, b T) RETURNS BOOL AS (a = b); SELECT SamePair(1, 'hello') FROM T",
        (
            "DEFINE TYPE T; "
            "DEFINE FUNCTION ApplyFunction(f FUNCTION(T) RETURNS BOOL, value T) RETURNS BOOL AS (f(value)); "
            "DEFINE PREDICATE IsHigh(v FLOAT) AS (v > 50.0); "
            "SELECT ApplyFunction(IsHigh, 'not_a_number') FROM Employees"
        ),
        (
            "DEFINE FUNCTION Compose<A, B, C>(f FUNCTION(B) RETURNS C, g FUNCTION(A) RETURNS B) RETURNS FUNCTION(A) RETURNS C AS (LAMBDA (x A) -> f(g(x))); "
            "DEFINE FUNCTION StrLen(s STRING) RETURNS INT AS (1); "
            "DEFINE FUNCTION Inc(x FLOAT) RETURNS FLOAT AS (x + 1.0); "
            "SELECT Compose(StrLen, Inc)(5.0)"
        ),
    ],
)
def test_phase2_hol07_rejects_generic_type_unification_conflicts(bad_sql: str):
    ast = sqlglot.parse_one(bad_sql, read=UrsinaSQL)
    with pytest.raises(UrsinasCompilerError) as exc_info:
        validate_fol_guards(ast, query_str=bad_sql)
    assert "HOL-07" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 2. Table-Returning Higher-Order Functions (RETURNS TABLE) in FROM & Nested
# ---------------------------------------------------------------------------
@doc_example(
    id="hol.flagship.table_returning_ho",
    layer="layer3_hol",
    section="reference/hol",
    title="Flagship HOL: Table-Returning Higher-Order Combinators (RETURNS TABLE)",
    order=20,
    grammar_rules=["define_function_stmt"],
    symbols=["connect"],
    summary="Pass tables and predicates into higher-order functions compiled into flat compacted CTEs.",
)
def test_phase2_table_returning_ho_functions_and_nested_ctes():
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "salary": [45000.0, 72000.0, 58000.0, 91000.0],
    })
    df_proj = pd.DataFrame({
        "id": [101.0, 102.0],
        "manager_id": [2.0, 4.0],
    })
    df_items = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "val": [5.0, 15.0, 25.0, 8.0],
    })

    # 2a. FilterEmployees(IsManager) with existential PREDICATE -> exact compacted rows {2, 4}
    sql_filter_mgr = """
    DEFINE PREDICATE IsManager(eid FLOAT) AS (SELECT * FROM Projects WHERE Projects.manager_id = eid);
    DEFINE FUNCTION FilterEmployees(pred PREDICATE(FLOAT)) RETURNS TABLE AS (
        SELECT * FROM Employees WHERE pred(Employees.id)
    );
    SELECT * FROM FilterEmployees(IsManager)
    """
    assert ul.parse_sql(sql_filter_mgr) is not None
    lowered_ast, _ = lower_hol_with_metadata(sqlglot.parse_one(sql_filter_mgr, read=UrsinaSQL), query_str=sql_filter_mgr)
    assert not any(isinstance(n, (DefineFunction, DefineType)) for n in lowered_ast.walk())

    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    conn.register("Projects", df_proj)
    cur = conn.cursor()
    cur.execute(sql_filter_mgr)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()
    np.testing.assert_allclose(sorted(out["id"].tolist()), [2.0, 4.0])
    np.testing.assert_allclose(sorted(out["salary"].tolist()), [72000.0, 91000.0])

    # 2b. FilterEmployees with inline LAMBDA + alias + outer WHERE filter
    sql_filter_lam = """
    DEFINE FUNCTION FilterEmployees(pred PREDICATE(FLOAT)) RETURNS TABLE AS (
        SELECT * FROM Employees WHERE pred(Employees.id)
    );
    SELECT fe.id, fe.salary FROM FilterEmployees(LAMBDA (id) -> id >= 2.0) fe WHERE fe.id <= 3.0
    """
    assert ul.parse_sql(sql_filter_lam) is not None
    conn2 = db.connect(":memory:")
    conn2.register("Employees", df_emp)
    cur2 = conn2.cursor()
    cur2.execute(sql_filter_lam)
    _assert_sec2_clean(cur2.get_sql_code())
    out2 = cur2.to_pandas()
    conn2.close()
    np.testing.assert_allclose(out2[out2["id"] > 0.0]["id"].values, [2.0, 3.0])

    # 2c. Nested table HO composition: TransformRel(FilterItems(Items, LAMBDA ...), LAMBDA ...)
    # --8<-- [start:sql]
    sql_nested = """
    DEFINE FUNCTION FilterItems(R TABLE, pred PREDICATE(FLOAT)) RETURNS TABLE AS (
        SELECT id, val FROM R WHERE pred(R.val)
    );
    DEFINE FUNCTION TransformRel(R TABLE, fn FUNCTION(FLOAT) RETURNS FLOAT) RETURNS TABLE AS (
        SELECT id, fn(val) AS out_val FROM R
    );
    SELECT * FROM TransformRel(FilterItems(Items, LAMBDA (v) -> v > 10.0), LAMBDA (x) -> x * 3.0 + 1.0)
    """
    # --8<-- [end:sql]
    assert ul.parse_sql(sql_nested) is not None
    conn3 = db.connect(":memory:")
    conn3.register("Items", df_items)
    cur3 = conn3.cursor()
    cur3.execute(sql_nested)
    _assert_sec2_clean(cur3.get_sql_code())
    out3 = cur3.to_pandas().sort_values("id")
    conn3.close()
    # Items with val > 10: id=2 (15 -> 46), id=3 (25 -> 76)
    np.testing.assert_allclose(out3["id"].values, [2.0, 3.0])
    np.testing.assert_allclose(out3["out_val"].values, [15.0 * 3.0 + 1.0, 25.0 * 3.0 + 1.0])

    # 2d. Negative HOL-06 check: non-TABLE literal passed to TABLE parameter
    bad_tbl_sql = (
        "DEFINE FUNCTION TransformRel(R TABLE, fn FUNCTION(FLOAT) RETURNS FLOAT) RETURNS TABLE AS "
        "(SELECT id, fn(val) AS out_val FROM R); "
        "SELECT * FROM TransformRel(42, LAMBDA (x) -> x)"
    )
    with pytest.raises(UrsinasCompilerError) as exc_info:
        validate_fol_guards(sqlglot.parse_one(bad_tbl_sql, read=UrsinaSQL), query_str=bad_tbl_sql)
    assert "HOL-06" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 3. Higher-Order Set Combinator: IsSubset(DomainExpr, P1, P2)
# ---------------------------------------------------------------------------
def test_phase2_is_subset_combinator():
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "dept": [1.0, 1.0, 2.0, 2.0],
        "salary": [40000.0, 80000.0, 60000.0, 30000.0],
    })
    df_proj = pd.DataFrame({
        "id": [10.0, 11.0],
        "manager_id": [2.0, 4.0],  # dept 1 mgr={2} subset of high_sal={2,3}; overall mgr={2,4} NOT subset!
    })
    df_sal = pd.DataFrame({
        "employee_id": [1.0, 2.0, 3.0, 4.0],
        "amount": [40000.0, 80000.0, 60000.0, 30000.0],
    })
    df_dummy = pd.DataFrame({"k": [1.0]})

    sql_template = """
    DEFINE PREDICATE SetOfManagers(eid FLOAT) AS (
        SELECT * FROM Projects WHERE Projects.manager_id = eid
    );
    DEFINE PREDICATE SetOfHighSalaryEmployees(eid FLOAT) AS (
        SELECT * FROM Salaries WHERE Salaries.employee_id = eid AND Salaries.amount > 50000.0
    );
    DEFINE FUNCTION IsSubset(Dom TABLE, p1 PREDICATE(FLOAT), p2 PREDICATE(FLOAT)) RETURNS BOOL AS (
        FOR ALL (Dom ctx CROSS_OK : p1(ctx.value) IMPLIES p2(ctx.value))
    );
    SELECT k, IsSubset({subq}, SetOfManagers, SetOfHighSalaryEmployees) AS is_sub
    FROM Dummy
    """

    # Case 1: Full Employees domain -> False because emp 4 is manager with salary 30k <= 50k
    sql_false = sql_template.format(subq="(SELECT e.id AS value FROM Employees e)")
    assert ul.parse_sql(sql_false) is not None
    conn = db.connect(":memory:")
    for name, df in [("Employees", df_emp), ("Projects", df_proj), ("Salaries", df_sal), ("Dummy", df_dummy)]:
        conn.register(name, df)
    cur = conn.cursor()
    cur.execute(sql_false)
    _assert_sec2_clean(cur.get_sql_code())
    assert bool(cur.to_pandas()["is_sub"].iloc[0]) is False
    conn.close()

    # Case 2: Filtered dept 1 subquery domain {1, 2} -> True because SetOfManagers={2} subset of {2}
    sql_true = sql_template.format(subq="(SELECT e.id AS value FROM Employees e WHERE e.dept = 1.0)")
    assert ul.parse_sql(sql_true) is not None
    conn2 = db.connect(":memory:")
    for name, df in [("Employees", df_emp), ("Projects", df_proj), ("Salaries", df_sal), ("Dummy", df_dummy)]:
        conn2.register(name, df)
    cur2 = conn2.cursor()
    cur2.execute(sql_true)
    _assert_sec2_clean(cur2.get_sql_code())
    assert bool(cur2.to_pandas()["is_sub"].iloc[0]) is True
    conn2.close()

    # Case 3: Empty domain -> vacuous True
    sql_empty = sql_template.format(subq="(SELECT e.id AS value FROM Employees e WHERE e.dept > 999.0)")
    conn3 = db.connect(":memory:")
    for name, df in [("Employees", df_emp), ("Projects", df_proj), ("Salaries", df_sal), ("Dummy", df_dummy)]:
        conn3.register(name, df)
    cur3 = conn3.cursor()
    cur3.execute(sql_empty)
    assert bool(cur3.to_pandas()["is_sub"].iloc[0]) is True
    conn3.close()


# ---------------------------------------------------------------------------
# 4. Higher-Order Relation Algebra: ComposeRel, SymmetricClosure, TransitiveClosure
# ---------------------------------------------------------------------------
def test_phase2_relation_algebra_combinators():
    df_edges_a = pd.DataFrame({
        "src": [1.0, 1.0, 2.0, 3.0],
        "dst": [2.0, 3.0, 4.0, 4.0],
    })
    df_edges_b = pd.DataFrame({
        "src": [2.0, 4.0, 4.0],
        "dst": [5.0, 6.0, 7.0],
    })
    df_cyc = pd.DataFrame({
        "src": [1.0, 2.0, 3.0, 4.0, 5.0],
        "dst": [2.0, 3.0, 4.0, 5.0, 3.0],
    })

    # ComposeRel + SymmetricClosure nested pipeline vs exact Python set oracle
    edges_a_set = {(1, 2), (1, 3), (2, 4), (3, 4)}
    edges_b_set = {(2, 5), (4, 6), (4, 7)}
    sym_a = edges_a_set | {(d, s) for s, d in edges_a_set}
    expected_comp_sym = sorted({(a, c) for (a, b1) in sym_a for (b2, c) in edges_b_set if b1 == b2})

    sql_rel_alg = """
    DEFINE FUNCTION SymmetricClosure(R TABLE) RETURNS TABLE AS (
        SELECT src, dst FROM R
        UNION
        SELECT dst AS src, src AS dst FROM R
    );
    DEFINE FUNCTION ComposeRel(R1 TABLE, R2 TABLE) RETURNS TABLE AS (
        SELECT a.src AS src, b.dst AS dst
        FROM R1 a
        JOIN R2 b ON a.dst = b.src
    );
    SELECT cr.src AS src, cr.dst AS dst
    FROM ComposeRel(SymmetricClosure(EdgesA), EdgesB) cr
    """
    assert ul.parse_sql(sql_rel_alg) is not None
    conn = db.connect(":memory:")
    conn.register("EdgesA", df_edges_a)
    conn.register("EdgesB", df_edges_b)
    cur = conn.cursor()
    cur.execute(sql_rel_alg)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    got_pairs = sorted({(int(r["src"]), int(r["dst"])) for _, r in out.iterrows()})
    assert got_pairs == expected_comp_sym

    # Bounded recursive TransitiveClosure(R) with MAX_DEPTH 2 (paths up to 3 hops)
    # 1->2, 1->3, 1->4; 2->3, 2->4, 2->5; 3->4, 3->5, 3->3; 4->5, 4->3, 4->4; 5->3, 5->4, 5->5
    cyc_adj = {1: [2], 2: [3], 3: [4], 4: [5], 5: [3]}
    expected_tc = set()
    for start in range(1, 6):
        frontier = set(cyc_adj[start])
        reached = set(frontier)
        for _ in range(2):
            nxt = set()
            for u in frontier:
                nxt.update(cyc_adj[u])
            reached.update(nxt)
            frontier = nxt
        for dst in reached:
            expected_tc.add((start, dst))

    sql_tc = """
    DEFINE FUNCTION TransitiveClosure(R TABLE) RETURNS TABLE AS (
        SELECT src, dst FROM R
        UNION
        SELECT tc.src AS src, r2.dst AS dst
        FROM TransitiveClosure tc
        JOIN R r2 ON tc.dst = r2.src
    ) MAX_DEPTH 2;
    SELECT * FROM TransitiveClosure(EdgesCyc)
    """
    assert ul.parse_sql(sql_tc) is not None
    conn2 = db.connect(":memory:")
    conn2.register("EdgesCyc", df_cyc)
    cur2 = conn2.cursor()
    cur2.execute(sql_tc)
    _assert_sec2_clean(cur2.get_sql_code())
    out2 = cur2.to_pandas()
    conn2.close()

    got_tc = {(int(r["src"]), int(r["dst"])) for _, r in out2.iterrows()}
    assert got_tc == expected_tc

    # Missing MAX_DEPTH on TransitiveClosure must be rejected by HOL-02
    bad_tc = (
        "DEFINE FUNCTION TransitiveClosure(R TABLE) RETURNS TABLE AS "
        "(SELECT src, dst FROM R UNION SELECT tc.src AS src, r2.dst AS dst FROM TransitiveClosure tc JOIN R r2 ON tc.dst = r2.src); "
        "SELECT * FROM TransitiveClosure(EdgesCyc)"
    )
    with pytest.raises(UrsinasCompilerError) as exc_info:
        validate_fol_guards(sqlglot.parse_one(bad_tc, read=UrsinaSQL), query_str=bad_tc)
    assert "HOL-02" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 5. Grammar SHA256 Zero-Drift Guard
# ---------------------------------------------------------------------------
def test_phase2_hol_required_zero_grammar_drift():
    root = Path(__file__).resolve().parents[2]
    root_hash = hashlib.sha256((root / "ursinasql.lark").read_bytes()).hexdigest()
    pkg_hash = hashlib.sha256((root / "ursina_sql" / "ursinasql.lark").read_bytes()).hexdigest()
    assert root_hash == pkg_hash
