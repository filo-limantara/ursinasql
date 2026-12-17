"""Verified Layer 3 documentation examples: Bounded Higher-Order Logic (HOL) & Guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sqlglot

import ursinas_dbapi as db
from ursina_sql.fol_lowering import validate_fol_guards
from ursina_sql.shape_inference import UrsinasCompilerError
from ursina_sql.ursinasqlv2 import UrsinaSQL
from tests.doc_registry import doc_example


@doc_example(
    id="layer3.define_type_and_currying",
    layer="layer3_hol",
    section="tutorials/layer3",
    title="Typed Closures, DEFINE FUNCTION, and Currying with LAMBDA",
    order=10,
    grammar_rules=["define_type_stmt", "define_function_stmt", "lambda_expr"],
    symbols=["connect"],
    summary="Build parameterized predicate factories via currying and bind reusable closures with LET.",
)
def test_doc_layer3_define_type_and_currying():
    # --8<-- [start:code]
    df_emp = pd.DataFrame({
        "emp_id": [1.0, 2.0, 3.0, 4.0],
        "salary": [42000.0, 65000.0, 88000.0, 51000.0],
    })
    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)

    # --8<-- [start:sql]
    sql = """
    DEFINE TYPE Salary AS FLOAT;
    DEFINE FUNCTION MakeMinSalary(thr Salary) RETURNS PREDICATE(Salary) AS (
        LAMBDA (s Salary) -> s >= thr
    );
    LET Min60k = MakeMinSalary(60000.0);
    SELECT emp_id, salary
    FROM Employees
    WHERE Min60k(salary)
    """
    # --8<-- [end:sql]
    cur = conn.cursor()
    cur.execute(sql)
    out = cur.to_pandas()
    conn.close()
    # --8<-- [end:code]

    active = out[out["emp_id"] > 0.0]
    np.testing.assert_allclose(sorted(active["emp_id"].tolist()), [2.0, 3.0])


@doc_example(
    id="layer3.generics_and_returns_table",
    layer="layer3_hol",
    section="tutorials/layer3",
    title="Parametric Generics <T> and RETURNS TABLE Higher-Order Combinators",
    order=20,
    grammar_rules=["define_function_stmt"],
    symbols=["connect"],
    summary="Write reusable generic functions and table-returning higher-order query combinators.",
)
def test_doc_layer3_generics_and_returns_table():
    # --8<-- [start:code]
    df_emp = pd.DataFrame({
        "emp_id": [1.0, 2.0, 3.0, 4.0],
        "dept": ["Ops", "Eng", "Eng", "Sales"],
        "salary": [48000.0, 72000.0, 91000.0, 55000.0],
    })
    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)

    # --8<-- [start:sql]
    sql = """
    DEFINE FUNCTION Identity<T>(x T) RETURNS T AS (x);
    DEFINE FUNCTION FilterTable(R TABLE, pred PREDICATE(FLOAT)) RETURNS TABLE AS (
        SELECT emp_id, dept, salary FROM R WHERE pred(R.salary)
    );
    SELECT Identity(fe.emp_id) AS emp_id, Identity(fe.dept) AS dept
    FROM FilterTable(Employees, LAMBDA (s) -> s >= 70000.0) fe
    """
    # --8<-- [end:sql]
    cur = conn.cursor()
    cur.execute(sql)
    out = cur.to_pandas().sort_values("emp_id")
    conn.close()
    # --8<-- [end:code]

    np.testing.assert_allclose(out["emp_id"].values, [2.0, 3.0])
    assert list(out["dept"]) == ["Eng", "Eng"]


@doc_example(
    id="layer3.finite_ho_quantifier_shifts",
    layer="layer3_hol",
    section="tutorials/layer3",
    title="Finite Higher-Order Quantifiers: Enterprise Two-Shift Scheduling",
    order=30,
    grammar_rules=["hol_there_exists_expr", "for_all_expr"],
    symbols=["connect"],
    summary="Test whether any candidate predicate inside an explicit finite family satisfies all conflict pairs.",
)
def test_doc_layer3_finite_ho_quantifier_shifts():
    # --8<-- [start:code]
    df_conflicts = pd.DataFrame({
        "emp_a": [1.0, 3.0],
        "emp_b": [2.0, 4.0],
    })
    df_dummy = pd.DataFrame({"row_id": [1.0]})

    conn = db.connect(":memory:")
    conn.register("Conflicts", df_conflicts)
    conn.register("Dummy", df_dummy)

    # --8<-- [start:sql]
    sql = """
    DEFINE PREDICATE OddBadgeDayShift(emp_id FLOAT) AS (emp_id % 2.0 = 1.0);
    DEFINE PREDICATE FirstTwoDayShift(emp_id FLOAT) AS (emp_id <= 2.0);
    SELECT
        THERE EXISTS (
            PREDICATE DayShift IN (
                OddBadgeDayShift,
                FirstTwoDayShift,
                LAMBDA (id) -> id = 1.0 OR id = 4.0
            ) :
            FOR ALL (
                Conflicts c CROSS_OK :
                (DayShift(c.emp_a) AND NOT DayShift(c.emp_b))
                OR (NOT DayShift(c.emp_a) AND DayShift(c.emp_b))
            )
        ) AS found_valid_shift_plan
    FROM Dummy
    """
    # --8<-- [end:sql]
    cur = conn.cursor()
    cur.execute(sql)
    out = cur.to_pandas()
    conn.close()
    # --8<-- [end:code]

    assert bool(out["found_valid_shift_plan"].iloc[0]) is True


@doc_example(
    id="layer3.hol_guards_safety",
    layer="layer3_hol",
    section="how-to/hol",
    title="HOL Termination & Type-Safety Guards (HOL-03 & HOL-04)",
    order=40,
    symbols=["validate_fol_guards", "UrsinasCompilerError"],
    summary="Verify compiler rejection of self-application (anti-Y-combinator) and unapplied escaping closures.",
)
def test_doc_layer3_hol_guards_safety():
    # --8<-- [start:code]
    bad_self_app = """
    DEFINE FUNCTION SelfApp(f FUNCTION(FUNCTION(FLOAT) RETURNS FLOAT) RETURNS FLOAT) RETURNS FLOAT AS (f(f));
    SELECT 1
    """
    bad_escape = """
    DEFINE FUNCTION MakeAdd(k FLOAT) RETURNS FUNCTION(FLOAT) RETURNS FLOAT AS (LAMBDA (x FLOAT) -> x + k);
    SELECT MakeAdd(5.0) AS raw_closure
    """

    for sql, expected_guard in ((bad_self_app, "HOL-03"), (bad_escape, "HOL-04")):
        ast = sqlglot.parse_one(sql, read=UrsinaSQL)
        with pytest.raises(UrsinasCompilerError) as exc_info:
            validate_fol_guards(ast, query_str=sql)
        assert expected_guard in str(exc_info.value)
    # --8<-- [end:code]
