"""Plan 43 Phase 3 Tests — First-Class DEFINE PREDICATE, Generalized Connectives, & HOL-Ready CallableRegistry."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sqlglot
import torch

import ursinas_dbapi as db
import ursina_sql.language as ul
from ursina_sql.executor import _validate_body_lines, _validate_generated_code
from ursina_sql.fol_types import CallableRegistry, TruthType
from ursina_sql.shape_inference import UrsinasCompilerError
from ursina_sql.ursinasqlv2 import UrsinaSQL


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
        import textwrap

        body = textwrap.dedent("\n".join(lines[body_start:body_end]))
        if body.strip():
            _validate_body_lines(body)
        assert "__fol_" not in body, f"Forbidden dunder FOL identifier in generated body:\n{body}"


# ---------------------------------------------------------------------------
# 1. Multi-Parameter DEFINE PREDICATE, Capture-Avoidance, & Deep Composition
# ---------------------------------------------------------------------------
def test_define_predicate_multiparam_capture_avoiding_and_composition():
    """Multi-parameter predicates support capture-avoiding swap calls and deep boolean composition."""
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0, 5.0],
        "age": [22.0, 45.0, 62.0, 17.0, 55.0],
        "a": [10.0, 30.0, 20.0, 5.0, 40.0],
        "b": [25.0, 15.0, 20.0, 12.0, 50.0],
    })

    sql = """
    DEFINE PREDICATE InRange(x FLOAT, lo FLOAT, hi FLOAT) AS (x >= lo AND x <= hi);
    DEFINE PREDICATE BaseGt(p FLOAT, q FLOAT) AS (p > q);
    DEFINE PREDICATE SwapGt(p FLOAT, q FLOAT) AS (BaseGt(q, p));
    DEFINE PREDICATE Eligible(age FLOAT, a FLOAT, b FLOAT) AS (
        InRange(age, 18.0, 60.0) AND (SwapGt(b, a) OR a = b)
    );
    SELECT id,
           InRange(age, 18.0, 60.0) AS adult_in_range,
           SwapGt(b, a) AS b_lt_a,
           Eligible(age, a, b) AS is_eligible
    FROM Employees
    WHERE Eligible(age, a, b) AND NOT SwapGt(a, b)
    """
    # Note: SwapGt(b, a) expands to BaseGt(a, b) == (a > b);
    # WHERE checks Eligible(age, a, b) AND NOT (b > a) == adult_in_range AND (a >= b).
    ul.parse_sql(sql)

    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    cur = conn.cursor()
    cur.execute(sql)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    # Row 1: age=22, a=10, b=25 -> in_range=T, a>b=F, eligible=F
    # Row 2: age=45, a=30, b=15 -> in_range=T, a>b=T, b>a=F -> eligible & not(b>a) = T
    # Row 3: age=62, a=20, b=20 -> in_range=F -> eligible = F
    # Row 4: age=17, a=5,  b=12 -> in_range=F -> eligible = F
    # Row 5: age=55, a=40, b=50 -> in_range=T, a>b=F -> eligible = F
    active = out[out["id"] > 0.0]
    np.testing.assert_allclose(active["id"].values, [2.0])
    np.testing.assert_array_equal(active["is_eligible"].values.astype(bool), [True])

    # Verify non-WHERE full projection parity against Python oracle
    sql_proj = """
    DEFINE PREDICATE InRange(x FLOAT, lo FLOAT, hi FLOAT) AS (x >= lo AND x <= hi);
    DEFINE PREDICATE BaseGt(p FLOAT, q FLOAT) AS (p > q);
    DEFINE PREDICATE SwapGt(p FLOAT, q FLOAT) AS (BaseGt(q, p));
    SELECT id,
           InRange(age, 18.0, 60.0) AS adult,
           SwapGt(b, a) AS a_gt_b
    FROM Employees
    """
    ul.parse_sql(sql_proj)
    conn2 = db.connect(":memory:")
    conn2.register("Employees", df_emp)
    cur2 = conn2.cursor()
    cur2.execute(sql_proj)
    out2 = cur2.to_pandas()
    conn2.close()

    exp_adult = ((df_emp["age"] >= 18.0) & (df_emp["age"] <= 60.0)).to_numpy()
    exp_agtb = (df_emp["a"] > df_emp["b"]).to_numpy()  # SwapGt(b, a) == BaseGt(a, b) == (a > b)!
    np.testing.assert_array_equal(out2["adult"].values.astype(bool), exp_adult)
    np.testing.assert_array_equal(out2["a_gt_b"].values.astype(bool), exp_agtb)


# ---------------------------------------------------------------------------
# 2. Existential SELECT-Body DEFINE PREDICATE & DEFINE RELATION Composition
# ---------------------------------------------------------------------------
def test_define_predicate_existential_select_and_relation_composition():
    """Existential SELECT-body predicates handle static & correlated thresholds, 0-row witnesses, and relation composition."""
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "dept_id": [10.0, 10.0, 20.0, 30.0],
        "target_sal": [60000.0, 90000.0, 50000.0, 10000.0],
        "is_mgr": [1.0, 0.0, 1.0, 0.0],
    })
    df_sal = pd.DataFrame({
        "employee_id": [1.0, 2.0, 2.0, 3.0],  # employee 4 has ZERO salary records
        "amount": [70000.0, 45000.0, 55000.0, 80000.0],
    })
    df_proj = pd.DataFrame({
        "id": [101.0, 102.0],
        "dept_id": [10.0, 20.0],
    })

    sql = """
    DEFINE RELATION Manager(emp_id INT, proj_id INT) AS (
        SELECT e.id AS emp_id, p.id AS proj_id
        FROM Employees e
        JOIN Projects p ON e.dept_id = p.dept_id
        WHERE e.is_mgr = 1.0
    );
    DEFINE PREDICATE HasHighSalary(eid INT, min_amt FLOAT) AS (
        SELECT * FROM Salaries s WHERE s.employee_id = eid AND s.amount > min_amt
    );
    SELECT e.id,
           HasHighSalary(e.id, 60000.0) AS high_fixed,
           HasHighSalary(e.id, e.target_sal) AS high_corr,
           (Manager(e.id, 101.0) AND HasHighSalary(e.id, 60000.0)) AS mgr101_high
    FROM Employees e
    """
    ul.parse_sql(sql)

    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    conn.register("Salaries", df_sal)
    conn.register("Projects", df_proj)
    cur = conn.cursor()
    cur.execute(sql)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    # high_fixed (> 60000): emp1 (70k)=T, emp2 (45k,55k)=F, emp3 (80k)=T, emp4 (none)=F
    np.testing.assert_array_equal(out["high_fixed"].values.astype(bool), [True, False, True, False])
    # high_corr (> target_sal): emp1(70k>60k)=T, emp2(55k>90k)=F, emp3(80k>50k)=T, emp4(none>10k)=F
    np.testing.assert_array_equal(out["high_corr"].values.astype(bool), [True, False, True, False])
    # mgr101_high: emp1 manages 101 & has >60k = T; others F
    np.testing.assert_array_equal(out["mgr101_high"].values.astype(bool), [True, False, False, False])

    # Negated existential + empty filter result check (min_amt=999999 -> 0 inner rows)
    sql_empty = """
    DEFINE PREDICATE HasUltra(eid INT, min_amt FLOAT) AS (
        SELECT * FROM Salaries s WHERE s.employee_id = eid AND s.amount > min_amt
    );
    SELECT e.id, NOT HasUltra(e.id, 999999.0) AS no_ultra FROM Employees e
    """
    ul.parse_sql(sql_empty)
    conn2 = db.connect(":memory:")
    conn2.register("Employees", df_emp)
    conn2.register("Salaries", df_sal)
    cur2 = conn2.cursor()
    cur2.execute(sql_empty)
    out2 = cur2.to_pandas()
    conn2.close()
    np.testing.assert_array_equal(out2["no_ultra"].values.astype(bool), [True, True, True, True])


# ---------------------------------------------------------------------------
# 3. Hybrid Symbolic + Learnable Neural Predicate (Gradient Flow & GUARD-03)
# ---------------------------------------------------------------------------
def test_hybrid_neural_predicate_training_and_guard03():
    """Learnable DEFINE PREDICATE with Optimized Tensor learns end-to-end under FOL composition & respects GUARD-03."""
    torch.manual_seed(17)
    df_data = pd.DataFrame({
        "age": [15.0, 25.0, 30.0, 35.0, 40.0],
        "feat": [-2.0, -1.5, 0.5, 1.5, 2.5],
        # Adult (age >= 18) with high feat has risk=1.0; minors stay 0.0
        "label": [0.0, 0.0, 1.0, 1.0, 1.0],
    })

    # GUARD-03 must reject implicit FUZZY predicate HighRisk(feat) inside crisp WHERE
    bad_fuzzy_where = """
    WITH PARAMETERS p AS (
        Optimized Tensor(1, init='ones') w,
        Optimized Tensor(1, init='zeros') b
    ),
    DEFINE PREDICATE HighRisk(x FLOAT) AS (sigmoid(x * p.w + p.b))
    SELECT age FROM d WHERE HighRisk(d.feat)
    """
    conn_bad = db.connect(":memory:")
    conn_bad.register("d", df_data)
    cur_bad = conn_bad.cursor()
    with pytest.raises(SystemExit):
        cur_bad.execute(bad_fuzzy_where)
    conn_bad.close()

    # Hybrid crisp symbolic predicate IsAdult + learnable neural predicate HighRisk trained via FOL PRODUCT t-norm
    sql_train = """
    CONFIG {
        model_mode = 'train', loss_id = 'loss_calc', logic_mode = 'product',
        optimizer = 'adam', lr = 0.25, epochs = 120, compile_model = False, auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1, init='zeros') w,
        Optimized Tensor(1, init='zeros') b
    ),
    DEFINE PREDICATE IsAdult(a FLOAT) AS (a >= 18.0),
    DEFINE PREDICATE HighRisk(x FLOAT) AS (sigmoid(x * p.w + p.b)),
    preds AS (
        SELECT
            ((IsAdult(d.age)::FUZZY) AND HighRisk(d.feat)) AS risk_score,
            d.label AS tgt
        FROM d
    ),
    loss_calc AS (
        SELECT mean((CAST(risk_score AS FLOAT) - tgt) * (CAST(risk_score AS FLOAT) - tgt)) AS loss_calc FROM preds
    )
    SELECT preds.risk_score AS risk_score FROM preds
    """
    ul.parse_sql(sql_train)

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

    assert w_val > 1.0, f"Expected positive weight pushed by FOL gradients, got {w_val}"
    assert risk[0] < 0.1 and risk[1] < 0.25 and risk[3] > 0.75 and risk[4] > 0.85

    # Crisp WHERE with explicit alpha-cut CAST(HighRisk(...) AS BOOL AT 0.5) & SOFT WHERE must both parse and run
    for valid_where in (
        "SOFT WHERE HighRisk(d.feat)",
        "WHERE CAST(HighRisk(d.feat) AS BOOL AT 0.5)",
    ):
        sql_w = f"""
        WITH PARAMETERS p AS (
            Optimized Tensor(1, init='ones') w,
            Optimized Tensor(1, init='zeros') b
        ),
        DEFINE PREDICATE HighRisk(x FLOAT) AS (sigmoid(x * p.w + p.b))
        SELECT d.age AS age FROM d {valid_where}
        """
        ul.parse_sql(sql_w)
        conn_v = db.connect(":memory:")
        conn_v.register("d", df_data)
        cur_v = conn_v.cursor()
        cur_v.execute(sql_w)
        out_v = cur_v.to_pandas()
        conn_v.close()
        assert len(out_v) == len(df_data)


# ---------------------------------------------------------------------------
# 4. Generalized Connectives: IFF, IF/THEN/ELSE, IF(), NOT TRUE, NOT FALSE (2VL & 3VL)
# ---------------------------------------------------------------------------
def test_generalized_connectives_iff_if_and_not_true_false_2vl_3vl():
    """Verify IFF, logical/numeric IF/THEN/ELSE, and NOT TRUE/NOT FALSE truth tables under 2VL and 3VL."""
    df_t = pd.DataFrame({
        "a": [1.0, 1.0, -1.0, -1.0],
        "b": [1.0, -1.0, 1.0, -1.0],
        "fval": [1.0, 0.0, 0.7, float("nan")],
    })

    # 1) Crisp IFF parity + IF cond THEN a ELSE b + IF(cond, a, b)
    sql_iff_if = """
    SELECT (a > 0.0 IFF b > 0.0) AS iff_crisp,
           ((a > 0.0) EQUIVALENT WITH (b > 0.0)) AS eq_crisp,
           IF a > 0.0 THEN 10.0 ELSE 20.0 AS if_num,
           IF a > 0.0 THEN TRUE ELSE FALSE AS if_bool,
           IF(b > 0.0, a + 1.0, a - 1.0) AS if_fn
    FROM t
    """
    ul.parse_sql(sql_iff_if)
    conn = db.connect(":memory:")
    conn.register("t", df_t)
    cur = conn.cursor()
    cur.execute(sql_iff_if)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    np.testing.assert_array_equal(out["iff_crisp"].values.astype(bool), [True, False, False, True])
    np.testing.assert_array_equal(out["eq_crisp"].values.astype(bool), [True, False, False, True])
    np.testing.assert_allclose(out["if_num"].values, [10.0, 10.0, 20.0, 20.0])
    np.testing.assert_array_equal(out["if_bool"].values.astype(bool), [True, True, False, False])
    np.testing.assert_allclose(out["if_fn"].values, [2.0, 0.0, 0.0, -2.0])

    # 2) Logical IF cond THEN ... ELSE ... inside WHERE
    sql_where_if = "SELECT a FROM t WHERE IF a > 0.0 THEN b > 0.0 ELSE b < 0.0"
    ul.parse_sql(sql_where_if)
    conn_w = db.connect(":memory:")
    conn_w.register("t", df_t)
    cur_w = conn_w.cursor()
    cur_w.execute(sql_where_if)
    out_w = cur_w.to_pandas()
    conn_w.close()
    # Keeps rows 0 (a=1,b=1) and 3 (a=-1,b=-1)
    np.testing.assert_allclose(out_w["a"].values, [1.0, 0.0, 0.0, -1.0])

    # 3) Residuated FUZZY IFF parity with EQUIVALENT WITH across product / lukasiewicz / godel
    for mode in ("product", "lukasiewicz", "godel"):
        sql_fiff = f"""
        CONFIG {{ logic_mode = '{mode}' }}
        SELECT (((a > 0.0)::FUZZY IFF (b > 0.0)::FUZZY)) AS lhs,
               (((a > 0.0)::FUZZY EQUIVALENT WITH (b > 0.0)::FUZZY)) AS rhs
        FROM t
        """
        conn_f = db.connect(":memory:")
        conn_f.register("t", df_t)
        cur_f = conn_f.cursor()
        cur_f.execute(sql_fiff, skip_lark=True)
        out_f = cur_f.to_pandas()
        conn_f.close()
        np.testing.assert_allclose(out_f["lhs"].values, out_f["rhs"].values, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out_f["lhs"].values, [1.0, 0.0, 0.0, 1.0], atol=1e-5)

    # 4) NOT TRUE / NOT FALSE truth tables under 2VL (default) vs 3VL (three_valued_null = True)
    # fval = [1.0 (TRUE), 0.0 (FALSE), 0.7 (FUZZY), NaN (NULL)]
    sql_2vl = """
    SELECT NOT TRUE(a > 0.0) AS nt_bool,
           NOT FALSE(a > 0.0) AS nf_bool,
           NOT TRUE(fval) AS nt_fval,
           NOT FALSE(fval) AS nf_fval,
           NOT FALSE(NULL) AS nf_null
    FROM t
    """
    ul.parse_sql(sql_2vl)
    conn2 = db.connect(":memory:")
    conn2.register("t", df_t)
    cur2 = conn2.cursor()
    cur2.execute(sql_2vl)
    _assert_sec2_clean(cur2.get_sql_code())
    out2 = cur2.to_pandas()
    conn2.close()

    np.testing.assert_array_equal(out2["nt_bool"].values.astype(bool), [False, False, True, True])
    np.testing.assert_array_equal(out2["nf_bool"].values.astype(bool), [True, True, False, False])
    np.testing.assert_allclose(out2["nt_fval"].values, [0.0, 1.0, 0.3, 1.0], atol=1e-5)
    np.testing.assert_allclose(out2["nf_fval"].values, [1.0, 0.0, 0.7, 0.0], atol=1e-5)  # 2VL: NaN -> 0.0
    np.testing.assert_array_equal(out2["nf_null"].values.astype(bool), [False, False, False, False])

    sql_3vl = """
    CONFIG { three_valued_null = True }
    SELECT NOT TRUE(fval) AS nt_fval,
           NOT FALSE(fval) AS nf_fval,
           NOT TRUE(NULL) AS nt_null,
           NOT FALSE(NULL) AS nf_null
    FROM t
    """
    ul.parse_sql(sql_3vl)
    conn3 = db.connect(":memory:")
    conn3.register("t", df_t)
    cur3 = conn3.cursor()
    cur3.execute(sql_3vl)
    _assert_sec2_clean(cur3.get_sql_code())
    out3 = cur3.to_pandas()
    conn3.close()

    np.testing.assert_allclose(out3["nt_fval"].values, [0.0, 1.0, 0.3, 1.0], atol=1e-5)
    np.testing.assert_allclose(out3["nf_fval"].values, [1.0, 0.0, 0.7, 1.0], atol=1e-5)  # 3VL: NaN -> 1.0!
    np.testing.assert_array_equal(out3["nt_null"].values.astype(bool), [True, True, True, True])
    np.testing.assert_array_equal(out3["nf_null"].values.astype(bool), [True, True, True, True])


# ---------------------------------------------------------------------------
# 5. Bounded Recursive Predicate (MAX_DEPTH K) & Unbounded Cycle Rejection
# ---------------------------------------------------------------------------
def test_define_predicate_bounded_recursion():
    """Bounded recursive DEFINE PREDICATE unrolls to finite depth K and rejects unbounded cycles."""
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0]})

    # DecBy2(x): checks x == 0 OR DecBy2(x - 2), bounded MAX_DEPTH 2 => true for x in {0, 2}, False for {1, 3, 4}
    sql_rec = """
    DEFINE PREDICATE IsZeroMod2UpTo2(x FLOAT) AS (
        x = 0.0 OR IsZeroMod2UpTo2(x - 2.0)
    ) MAX_DEPTH 2;
    SELECT x, IsZeroMod2UpTo2(x) AS ok FROM t
    """
    ul.parse_sql(sql_rec)
    conn = db.connect(":memory:")
    conn.register("t", df)
    cur = conn.cursor()
    cur.execute(sql_rec)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()
    np.testing.assert_array_equal(out["ok"].values.astype(bool), [True, False, True, False, False])

    bad_unbounded = """
    DEFINE PREDICATE BadRec(x FLOAT) AS (x = 0.0 OR BadRec(x - 1.0));
    SELECT BadRec(x) FROM t
    """
    conn_b = db.connect(":memory:")
    conn_b.register("t", df)
    cur_b = conn_b.cursor()
    with pytest.raises(SystemExit):
        cur_b.execute(bad_unbounded)
    conn_b.close()


# ---------------------------------------------------------------------------
# 6. HOL-Readiness CallableRegistry Smoke Test & Byte-Identical Grammars
# ---------------------------------------------------------------------------
def test_callable_registry_unified_hol_readiness():
    """CallableRegistry resolves FUNCTION, crisp/neural PREDICATE, and RELATION uniformly from AST."""
    sql = """
    CONFIG { model_mode = 'compile', loss_id = 'loss_c' }
    WITH PARAMETERS p AS (
        Optimized Tensor(1, init='ones') w
    ),
    FUNCTION scale_x(v) AS (v * 2.0),
    DEFINE PREDICATE IsPositive(v FLOAT) AS (v > 0.0),
    DEFINE PREDICATE NeuralRisk(v FLOAT) AS (sigmoid(v * p.w)),
    DEFINE RELATION PosPairs(id INT, score FLOAT) AS (SELECT id, score FROM tbl WHERE score > 0.0),
    loss_c AS (
        SELECT mean(NeuralRisk(tbl.score)) AS loss_c FROM tbl
    )
    SELECT scale_x(tbl.score) AS s FROM tbl
    """
    ast = sqlglot.parse_one(sql, read=UrsinaSQL)
    reg = CallableRegistry.from_ast(ast)

    fn_spec = reg.resolve("scale_x", {"FUNCTION"})
    assert fn_spec is not None and fn_spec.kind == "FUNCTION"
    assert fn_spec.params == (("v", "ANY"),)
    assert fn_spec.return_type == TruthType.NUMERIC
    assert fn_spec.is_learnable is False

    crisp_spec = reg.resolve("IsPositive", {"PREDICATE"})
    assert crisp_spec is not None and crisp_spec.kind == "PREDICATE"
    assert crisp_spec.return_type == TruthType.BOOL
    assert crisp_spec.is_learnable is False

    neural_spec = reg.resolve("neuralrisk", {"PREDICATE", "FUNCTION"})
    assert neural_spec is not None and neural_spec.kind == "PREDICATE"
    assert neural_spec.return_type == TruthType.FUZZY
    assert neural_spec.is_learnable is True

    rel_spec = reg.resolve("PosPairs", {"RELATION"})
    assert rel_spec is not None and rel_spec.kind == "RELATION"
    assert rel_spec.return_type == TruthType.TABLE
    assert len(reg.list_specs()) == 4


def test_grammars_remain_byte_identical_after_phase3():
    """Confirm both .lark files remain byte-identical SHA256 after Phase 3 IF/THEN/ELSE support."""
    root = Path(__file__).resolve().parents[2]
    top_lark = (root / "ursinasql.lark").read_bytes()
    pkg_lark = (root / "ursina_sql" / "ursinasql.lark").read_bytes()
    assert hashlib.sha256(top_lark).hexdigest() == hashlib.sha256(pkg_lark).hexdigest()
