"""Plan 43b — HOL Phase 1 Tests: Lambdas, First-Class Callables, Currying & Capture-Avoiding Beta-Reduction."""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import pytest
import sqlglot

import ursinas_dbapi as db
import ursina_sql.language as ul
from ursina_sql.executor import _validate_body_lines, _validate_generated_code
from ursina_sql.hol_lowering import lower_hol_with_metadata
from ursina_sql.shape_inference import UrsinasCompilerError
from ursina_sql.ursinasqlv2 import LambdaCall, LambdaExpr, UrsinaSQL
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
# 1. Direct Inline Lambdas (Arrow & Lisp-style), Nested Curried, Inside EXISTS
# ---------------------------------------------------------------------------
def test_phase1_direct_inline_and_lisp_lambdas():
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "salary": [42000.0, 68000.0, 51000.0, 39000.0],
    })
    df_sal = pd.DataFrame({
        "employee_id": [1.0, 2.0, 3.0, 3.0, 4.0],
        "amount": [42000.0, 68000.0, 45000.0, 55000.0, 39000.0],
    })

    for lam_syntax in ("(LAMBDA (x) -> x > 50000.0)(e.salary)", "(LAMBDA (x) x > 50000.0)(e.salary)"):
        sql = f"""
        SELECT e.id AS id,
               (LAMBDA (a, b) -> a + b * 2.0)(e.id, e.salary) AS combo,
               (LAMBDA (x) -> (LAMBDA (y) -> x - y))(e.salary)(e.id) AS diff
        FROM Employees e
        WHERE {lam_syntax}
        """
        assert ul.parse_sql(sql) is not None
        conn = db.connect(":memory:")
        conn.register("Employees", df_emp)
        cur = conn.cursor()
        cur.execute(sql)
        _assert_sec2_clean(cur.get_sql_code())
        out = cur.to_pandas()
        conn.close()

        active = out[out["id"] > 0.0]
        np.testing.assert_allclose(sorted(active["id"].tolist()), [2.0, 3.0])
        np.testing.assert_allclose(
            active.sort_values("id")["combo"].values,
            [2.0 + 68000.0 * 2.0, 3.0 + 51000.0 * 2.0],
        )
        np.testing.assert_allclose(
            active.sort_values("id")["diff"].values,
            [68000.0 - 2.0, 51000.0 - 3.0],
        )

    # Lambda inside correlated EXISTS subquery
    sql_exists = """
    SELECT e.id AS id
    FROM Employees e
    WHERE EXISTS (
        SELECT *
        FROM Salaries s
        WHERE s.employee_id = e.id AND (LAMBDA (x) x > 50000.0)(s.amount)
    )
    """
    assert ul.parse_sql(sql_exists) is not None
    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    conn.register("Salaries", df_sal)
    cur = conn.cursor()
    cur.execute(sql_exists)
    _assert_sec2_clean(cur.get_sql_code())
    out_ex = cur.to_pandas()
    conn.close()

    np.testing.assert_allclose(sorted(out_ex[out_ex["id"] > 0.0]["id"].tolist()), [2.0, 3.0])


# ---------------------------------------------------------------------------
# 2. First-Class Named Callables & Higher-Order Predicate Combinators
# ---------------------------------------------------------------------------
def test_phase1_first_class_callables_and_ho_combinators():
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "salary": [70000.0, 80000.0, 40000.0, 90000.0],
    })
    df_proj = pd.DataFrame({
        "id": [10.0, 11.0, 12.0],
        "manager_id": [1.0, 2.0, 3.0],  # 4 is NOT a manager
    })
    df_sal = pd.DataFrame({
        "employee_id": [1.0, 2.0, 3.0, 4.0],
        "amount": [45000.0, 80000.0, 40000.0, 90000.0],  # managers 1(45k), 2(80k), 3(40k); high pay: 2, 4 -> intersection: {2}
    })

    # 2a. FilterSalary with named FUNCTION(FLOAT) RETURNS BOOL and inline LAMBDA + scalar SELECT CASE WHEN body
    sql_filter = """
    DEFINE FUNCTION SalaryAboveThreshold(sal FLOAT) RETURNS BOOL AS (sal > 50000.0);
    DEFINE FUNCTION FilterSalary(sal FLOAT, cond FUNCTION(FLOAT) RETURNS BOOL) RETURNS BOOL AS (
        SELECT CASE WHEN cond(sal) THEN TRUE ELSE FALSE END
    );
    SELECT e.id AS id
    FROM Employees e
    WHERE FilterSalary(e.salary, SalaryAboveThreshold)
      AND NOT FilterSalary(e.salary, LAMBDA (s) -> s > 85000.0)
    """
    assert ul.parse_sql(sql_filter) is not None
    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    cur = conn.cursor()
    cur.execute(sql_filter)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()
    # salary > 50000 and NOT > 85000 -> rows 1 (70k), 2 (80k)
    np.testing.assert_allclose(sorted(out[out["id"] > 0.0]["id"].tolist()), [1.0, 2.0])

    # 2b. Unapplied higher-order combinator over existential DEFINE PREDICATEs
    sql_and_ho = """
    DEFINE PREDICATE IsManager(employee_id FLOAT) AS (
        SELECT EXISTS (SELECT * FROM Projects WHERE Projects.manager_id = employee_id)
    );
    DEFINE PREDICATE HasHighSalary(employee_id FLOAT) AS (
        SELECT EXISTS (SELECT * FROM Salaries WHERE Salaries.employee_id = employee_id AND Salaries.amount > 50000.0)
    );
    DEFINE PREDICATE AndPredicate(p1 PREDICATE(FLOAT), p2 PREDICATE(FLOAT), eid FLOAT) AS (
        p1(eid) AND p2(eid)
    );
    SELECT e.id AS id
    FROM Employees e
    WHERE AndPredicate(IsManager, HasHighSalary, e.id)
    """
    assert ul.parse_sql(sql_and_ho) is not None
    conn2 = db.connect(":memory:")
    conn2.register("Employees", df_emp)
    conn2.register("Projects", df_proj)
    conn2.register("Salaries", df_sal)
    cur2 = conn2.cursor()
    cur2.execute(sql_and_ho)
    _assert_sec2_clean(cur2.get_sql_code())
    out2 = cur2.to_pandas()
    conn2.close()
    np.testing.assert_allclose(out2[out2["id"] > 0.0]["id"].tolist(), [2.0])

    # 2c. Pre-applied bare PREDICATE combinator: AndPredicatePre(IsManager(e.id), HasHighSalary(e.id))
    sql_and_pre = """
    DEFINE PREDICATE IsManager(employee_id FLOAT) AS (
        SELECT EXISTS (SELECT * FROM Projects WHERE Projects.manager_id = employee_id)
    );
    DEFINE PREDICATE HasHighSalary(employee_id FLOAT) AS (
        SELECT EXISTS (SELECT * FROM Salaries WHERE Salaries.employee_id = employee_id AND Salaries.amount > 50000.0)
    );
    DEFINE PREDICATE AndPredicatePre(p1 PREDICATE, p2 PREDICATE) AS (p1 AND p2);
    SELECT e.id AS id
    FROM Employees e
    WHERE AndPredicatePre(IsManager(e.id), HasHighSalary(e.id))
    """
    assert ul.parse_sql(sql_and_pre) is not None
    conn3 = db.connect(":memory:")
    conn3.register("Employees", df_emp)
    conn3.register("Projects", df_proj)
    conn3.register("Salaries", df_sal)
    cur3 = conn3.cursor()
    cur3.execute(sql_and_pre)
    _assert_sec2_clean(cur3.get_sql_code())
    out3 = cur3.to_pandas()
    conn3.close()
    np.testing.assert_allclose(out3[out3["id"] > 0.0]["id"].tolist(), [2.0])


# ---------------------------------------------------------------------------
# 3. Currying, Partial Application & LET-Bound Closures (with Outer LET Capture)
# ---------------------------------------------------------------------------
@doc_example(
    id="hol.flagship.currying_closures",
    layer="layer3_hol",
    section="reference/hol",
    title="Flagship HOL: Currying, Partial Application & LET Closures",
    order=10,
    grammar_rules=["define_function_stmt", "lambda_expr", "let_expr"],
    symbols=["connect"],
    summary="Multi-stage curried functions, higher-order predicate combinators, and LET-bound closures.",
)
def test_phase1_currying_partial_application_and_let_closures():
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "salary": [40000.0, 55000.0, 75000.0, 30000.0],
    })

    # --8<-- [start:sql]
    sql = """
    LET base_thr = 50000.0;
    DEFINE FUNCTION MakeThresholdCheck(thr FLOAT) RETURNS PREDICATE(FLOAT) AS (
        LAMBDA (x FLOAT) -> x > thr
    );
    DEFINE FUNCTION MakeAdder(bias FLOAT) RETURNS FUNCTION(FLOAT) RETURNS FLOAT AS (
        LAMBDA (x FLOAT) -> x + bias
    );
    DEFINE FUNCTION MakeAffine(a FLOAT) RETURNS FUNCTION(FLOAT) RETURNS FUNCTION(FLOAT) RETURNS FLOAT AS (
        LAMBDA (b FLOAT) -> (LAMBDA (x FLOAT) -> a * x + b)
    );
    DEFINE PREDICATE IsSenior(id FLOAT) AS (id >= 2.0);
    DEFINE PREDICATE UnderFour(id FLOAT) AS (id < 4.0);
    DEFINE FUNCTION AndComb(p1 PREDICATE(FLOAT), p2 PREDICATE(FLOAT)) RETURNS PREDICATE(FLOAT) AS (
        LAMBDA (eid FLOAT) -> p1(eid) AND p2(eid)
    );
    LET HighPay = MakeThresholdCheck(base_thr);
    LET SeniorValid = AndComb(IsSenior, UnderFour);
    SELECT e.id AS id,
           MakeAdder(1000.0)(e.salary) AS plus_1k,
           MakeAffine(2.0)(100.0)(e.id) AS affine_id
    FROM Employees e
    WHERE HighPay(e.salary) AND SeniorValid(e.id)
    """
    # --8<-- [end:sql]
    assert ul.parse_sql(sql) is not None
    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    cur = conn.cursor()
    cur.execute(sql)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    # Rows satisfying id >= 2 & id < 4 & salary > 50000: ids 2.0, 3.0
    active = out[out["id"] > 0.0].sort_values("id")
    np.testing.assert_allclose(active["id"].values, [2.0, 3.0])
    np.testing.assert_allclose(active["plus_1k"].values, [56000.0, 76000.0])
    np.testing.assert_allclose(active["affine_id"].values, [2.0 * 2.0 + 100.0, 2.0 * 3.0 + 100.0])


# ---------------------------------------------------------------------------
# 4. Capture-Avoiding Substitution (Alpha-Renaming) & Shadowing
# ---------------------------------------------------------------------------
def test_phase1_capture_avoiding_alpha_renaming_and_shadowing():
    df_tbl = pd.DataFrame({
        "id": [1.0, 2.0, 3.0],
        "y": [25.0, 40.0, 7.5],
        "v": [4.0, 9.0, 12.0],
    })

    sql_capture = """
    DEFINE FUNCTION MakeDiff(x FLOAT) RETURNS FUNCTION(FLOAT) RETURNS FLOAT AS (
        LAMBDA (y FLOAT) -> x - y
    );
    LET SubFromY = MakeDiff(y);
    SELECT id, SubFromY(10.0) AS res FROM tbl
    """
    assert ul.parse_sql(sql_capture) is not None
    conn = db.connect(":memory:")
    conn.register("tbl", df_tbl)
    cur = conn.cursor()
    cur.execute(sql_capture)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    # Must compute tbl.y - 10.0 (NOT captured 0.0!)
    np.testing.assert_allclose(out["res"].values, df_tbl["y"].values - 10.0)

    sql_shadow = """
    LET x = 100.0;
    SELECT id,
           x AS outer_x,
           (LAMBDA (x) -> x + 1.0)(v) AS inner_res
    FROM tbl
    """
    assert ul.parse_sql(sql_shadow) is not None
    conn2 = db.connect(":memory:")
    conn2.register("tbl", df_tbl)
    cur2 = conn2.cursor()
    cur2.execute(sql_shadow)
    _assert_sec2_clean(cur2.get_sql_code())
    out2 = cur2.to_pandas()
    conn2.close()

    np.testing.assert_allclose(out2["outer_x"].values, [100.0, 100.0, 100.0])
    np.testing.assert_allclose(out2["inner_res"].values, df_tbl["v"].values + 1.0)


# ---------------------------------------------------------------------------
# 5. Bounded Recursive DEFINE FUNCTION (MAX_DEPTH K)
# ---------------------------------------------------------------------------
def test_phase1_bounded_recursive_define_function():
    df_tbl = pd.DataFrame({"id": [1.0, 2.0]})
    sql = """
    DEFINE FUNCTION Fact(n INT) RETURNS INT AS (
        CASE WHEN n <= 1 THEN 1 ELSE n * Fact(n - 1) END
    ) MAX_DEPTH 10;
    SELECT id, Fact(5) AS fact5 FROM tbl
    """
    assert ul.parse_sql(sql) is not None
    conn = db.connect(":memory:")
    conn.register("tbl", df_tbl)
    cur = conn.cursor()
    cur.execute(sql)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    np.testing.assert_allclose(out["fact5"].values, [120.0, 120.0])


# ---------------------------------------------------------------------------
# 6. Differentiable PyTorch Autograd through Curried Closures & HO Combinators
# ---------------------------------------------------------------------------
def test_phase1_differentiable_autograd_through_curried_closures():
    df_data = pd.DataFrame({
        "age": [25.0, 30.0, 15.0, 35.0, 40.0, 12.0],
        "feat": [-2.0, -1.0, 3.0, 1.5, 2.5, 2.0],
        "label": [0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
    })

    sql_train = """
    CONFIG {
        model_mode = 'train', loss_id = 'loss_calc', logic_mode = 'product',
        optimizer = 'adam', lr = 0.25, epochs = 140, compile_model = False, auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1, init='zeros') w,
        Optimized Tensor(1, init='zeros') b
    ),
    DEFINE FUNCTION MakeNeuralScorer(scale FLOAT) RETURNS FUNCTION(FLOAT) RETURNS FLOAT AS (
        LAMBDA (x FLOAT) -> sigmoid(scale * (x * p.w + p.b))
    ),
    LET Scorer = MakeNeuralScorer(1.0),
    DEFINE PREDICATE IsAdult(a FLOAT) AS (a >= 18.0),
    DEFINE FUNCTION CombinePred(
        p1 PREDICATE(FLOAT),
        fn FUNCTION(FLOAT) RETURNS FLOAT,
        age FLOAT,
        feat FLOAT
    ) RETURNS FUZZY AS (
        (p1(age)::FUZZY) AND fn(feat)
    ),
    preds AS (
        SELECT
            CombinePred(IsAdult, Scorer, d.age, d.feat) AS risk_score,
            d.label AS tgt
        FROM d
    ),
    loss_calc AS (
        SELECT mean((CAST(risk_score AS FLOAT) - tgt) * (CAST(risk_score AS FLOAT) - tgt)) AS loss_calc
        FROM preds
    )
    SELECT preds.risk_score AS risk_score FROM preds
    """
    assert ul.parse_sql(sql_train) is not None
    conn = db.connect(":memory:")
    conn.register("d", df_data)
    cur = conn.cursor()
    cur.execute(sql_train)
    _assert_sec2_clean(cur.get_sql_code())
    model = cur.get_dataframe()

    assert model.loss_history[-1] < model.loss_history[0] * 0.1
    model.eval()
    risk = model.forward(d=df_data).detach().cpu().numpy().reshape(-1)
    w_val = float(model.p_w.detach().cpu().reshape(-1)[0])
    conn.close()

    assert w_val > 1.0, f"Expected positive gradient update on p.w through closure, got {w_val}"
    # Rows 0,1 (negative feat) < 0.15; rows 2,5 (minor age < 18) == 0.0; rows 3,4 (adult + pos feat) > 0.75
    assert risk[0] < 0.15 and risk[1] < 0.25
    assert risk[2] < 1e-6 and risk[5] < 1e-6
    assert risk[3] > 0.75 and risk[4] > 0.85


# ---------------------------------------------------------------------------
# 7. Anonymous CallableSpec Registration & Expansion AST Node Budget Guard
# ---------------------------------------------------------------------------
def test_phase1_anonymous_callable_spec_and_ast_budget_guard():
    sql = (
        "WITH PARAMETERS p AS (Optimized Tensor(1, init='zeros') w) "
        "SELECT (LAMBDA (x FLOAT) -> x * p.w)(salary) AS weighted FROM Employees"
    )
    ast = sqlglot.parse_one(sql, read=UrsinaSQL)
    lowered, anon_reg = lower_hol_with_metadata(ast, query_str=sql)

    assert len(anon_reg.list_specs()) == 1
    spec = anon_reg.get("_hol_lam_0")
    assert spec is not None
    assert spec.is_learnable is True
    assert not any(isinstance(n, (LambdaExpr, LambdaCall)) for n in lowered.walk())

    # Exponential doubling via chained lambda applications hits AST / beta step budget safely
    blowup_sql = """
    DEFINE FUNCTION Dup(x INT) RETURNS INT AS (x + x);
    DEFINE FUNCTION Nest1(x INT) RETURNS INT AS (Dup(Dup(Dup(Dup(x)))));
    DEFINE FUNCTION Nest2(x INT) RETURNS INT AS (Nest1(Nest1(Nest1(Nest1(x)))));
    DEFINE FUNCTION Nest3(x INT) RETURNS INT AS (Nest2(Nest2(Nest2(Nest2(x)))));
    SELECT Nest3(a) FROM tbl
    """
    ast_bad = sqlglot.parse_one(blowup_sql, read=UrsinaSQL)
    with pytest.raises(UrsinasCompilerError):
        lower_hol_with_metadata(ast_bad, query_str=blowup_sql)
