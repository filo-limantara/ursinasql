"""Plan 43 Phase 2 Tests — Immutable LET, DEFINE DOMAIN + DEFINE SCHEMA ON, and DEFINE RELATION."""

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
from ursina_sql.fol_domains import DomainViolationError, validate_safe_regex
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
# 1. Immutable LET Bindings (Scalar Expression, Scalar Subquery, Table, Autograd)
# ---------------------------------------------------------------------------
def test_let_scalar_expr_and_with_form():
    """Chained immutable scalar LET expressions work in both preamble and WITH forms."""
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "salary": [45000.0, 60000.0, 75000.0, 50000.0],
    })

    sql_preamble = """
    LET threshold = 50000.0;
    LET bonus = threshold * 0.1;
    SELECT id, salary + bonus AS adjusted
    FROM Employees
    WHERE salary > threshold
    """
    ul.parse_sql(sql_preamble)

    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    cur = conn.cursor()
    cur.execute(sql_preamble)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    expected = df_emp[df_emp["salary"] > 50000.0].copy()
    mask_expected = (df_emp["salary"] > 50000.0).to_numpy()
    np.testing.assert_allclose(out["id"].values > 0.0, mask_expected)
    active = out[out["id"] > 0.0]
    np.testing.assert_allclose(active["id"].values, expected["id"].values, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(active["adjusted"].values, (expected["salary"] + 5000.0).values, rtol=1e-5, atol=1e-5)

    sql_with = """
    WITH
        LET threshold = 50000.0,
        LET scale_f = 1.1
    SELECT id, salary * scale_f AS bumped
    FROM Employees
    WHERE salary > threshold
    """
    ul.parse_sql(sql_with)

    conn2 = db.connect(":memory:")
    conn2.register("Employees", df_emp)
    cur2 = conn2.cursor()
    cur2.execute(sql_with)
    _assert_sec2_clean(cur2.get_sql_code())
    out2 = cur2.to_pandas()
    conn2.close()

    np.testing.assert_allclose(out2["id"].values > 0.0, mask_expected)
    active2 = out2[out2["id"] > 0.0]
    np.testing.assert_allclose(active2["id"].values, expected["id"].values, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(active2["bumped"].values, (expected["salary"] * 1.1).values, rtol=1e-4, atol=1e-2)


def test_let_scalar_subquery_avg_threshold():
    """Scalar subquery LET binds aggregate metric and broadcasts cleanly across rows."""
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0, 5.0],
        "salary": [40000.0, 50000.0, 60000.0, 80000.0, 90000.0],
    })
    mean_sal = float(df_emp["salary"].mean())  # 64000.0

    sql = """
    LET avg_sal = (SELECT AVG(salary) FROM Employees);
    SELECT id, salary, avg_sal AS mean_sal
    FROM Employees
    WHERE salary > avg_sal
    """
    ul.parse_sql(sql)

    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    cur = conn.cursor()
    cur.execute(sql)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    expected = df_emp[df_emp["salary"] > mean_sal]
    mask_exp = (df_emp["salary"] > mean_sal).to_numpy()
    np.testing.assert_allclose(out["id"].values > 0.0, mask_exp)
    active = out[out["id"] > 0.0]
    np.testing.assert_allclose(active["id"].values, expected["id"].values, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(active["mean_sal"].values, np.full(len(expected), mean_sal), rtol=1e-4, atol=1e-1)


def test_let_table_binding_and_differentiable_tensor():
    """Table LET lowers to a reusable CTE, and scalar LET preserves PyTorch gradients through Optimized Tensor."""
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "salary": [42000.0, 65000.0, 85000.0, 55000.0],
    })
    sql_tbl = """
    LET high_emp AS TABLE = (SELECT id, salary FROM Employees WHERE salary >= 60000.0);
    SELECT id, salary FROM high_emp
    """
    ul.parse_sql(sql_tbl)

    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)
    cur = conn.cursor()
    cur.execute(sql_tbl)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()
    active_ids = out[out["id"] > 0.0]["id"].values
    np.testing.assert_allclose(active_ids, [2.0, 3.0], rtol=1e-5, atol=1e-5)

    # Differentiable autograd flow through LET binding over Optimized Tensor
    torch.manual_seed(7)
    df_xy = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0],
        "y": [5.0, 8.0, 11.0, 14.0],  # y = 3x + 2
    })
    sql_train = """
    CONFIG {
        model_mode = 'train', loss_id = 'loss_cte',
        optimizer = 'adam', lr = 0.2, epochs = 80, compile_model = False, auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1, init='zeros') w,
        Optimized Tensor(1, init='zeros') b
    ),
    LET affine_pred = data.x * p.w + p.b,
    pred_cte AS (
        SELECT affine_pred AS y_hat, data.y AS y_true FROM data
    ),
    loss_cte AS (
        SELECT mean((y_hat - y_true) * (y_hat - y_true)) AS loss_cte FROM pred_cte
    )
    SELECT pred_cte.y_hat AS y_hat FROM pred_cte
    """
    ul.parse_sql(sql_train)
    conn_tr = db.connect(":memory:")
    conn_tr.register("data", df_xy)
    cur_tr = conn_tr.cursor()
    cur_tr.execute(sql_train)
    _assert_sec2_clean(cur_tr.get_sql_code())
    model = cur_tr.get_dataframe()
    conn_tr.close()

    assert model.loss_history[-1] < model.loss_history[0] * 0.05
    w_val = float(model.p_w.detach().cpu().reshape(-1)[0])
    b_val = float(model.p_b.detach().cpu().reshape(-1)[0])
    assert abs(w_val - 3.0) < 0.35
    assert abs(b_val - 2.0) < 0.5


# ---------------------------------------------------------------------------
# 2. DEFINE DOMAIN + DEFINE SCHEMA ON (Range, Pattern + ReDoS, Set/IN, Hinge)
# ---------------------------------------------------------------------------
def test_domain_range_strict_filter_and_check_domain():
    """Range domain supports strict (DomainViolationError), filter rewrite, and CHECK_DOMAIN."""
    df_valid = pd.DataFrame({"id": [1.0, 2.0, 3.0], "age": [17.0, 35.0, 60.0]})
    df_bad = pd.DataFrame({"id": [1.0, 2.0, 3.0, 4.0], "age": [15.0, 28.0, 65.0, 40.0]})

    sql_strict = """
    DEFINE DOMAIN age_dom AS INT CHECK (VALUE BETWEEN 17 AND 60);
    DEFINE SCHEMA ON Employees (age age_dom);
    SELECT id FROM Employees
    """
    ul.parse_sql(sql_strict)

    # Valid input succeeds
    conn1 = db.connect(":memory:")
    conn1.register("Employees", df_valid)
    cur1 = conn1.cursor()
    cur1.execute(sql_strict)
    _assert_sec2_clean(cur1.get_sql_code())
    out1 = cur1.to_pandas()
    conn1.close()
    np.testing.assert_allclose(out1["id"].values, [1.0, 2.0, 3.0])

    # Invalid input raises DomainViolationError naming violating row indices [0, 2]
    conn2 = db.connect(":memory:")
    conn2.register("Employees", df_bad)
    cur2 = conn2.cursor()
    cur2.execute(sql_strict)
    with pytest.raises(DomainViolationError) as exc_info:
        cur2.to_pandas()
    conn2.close()
    err = exc_info.value
    assert err.table_name == "Employees"
    assert err.column_name == "age"
    assert err.domain_name == "age_dom"
    assert err.violating_indices == [0, 2]

    # Filter mode cleanly retains only valid rows
    sql_filter = """
    CONFIG { domain_mode = 'filter' }
    DEFINE DOMAIN age_dom AS INT CHECK (VALUE BETWEEN 17 AND 60);
    DEFINE SCHEMA ON Employees (age age_dom);
    SELECT id, age FROM Employees
    """
    ul.parse_sql(sql_filter)
    conn3 = db.connect(":memory:")
    conn3.register("Employees", df_bad)
    cur3 = conn3.cursor()
    cur3.execute(sql_filter)
    _assert_sec2_clean(cur3.get_sql_code())
    out3 = cur3.to_pandas()
    conn3.close()
    np.testing.assert_allclose(out3["id"].values, [2.0, 4.0])
    np.testing.assert_allclose(out3["age"].values, [28.0, 40.0])

    # Explicit CHECK_DOMAIN(expr, domain) functional primitive
    sql_chk = """
    DEFINE DOMAIN age_dom AS INT CHECK (VALUE >= 17 AND VALUE <= 60);
    SELECT id, CHECK_DOMAIN(age, age_dom) AS is_valid FROM Employees
    """
    ul.parse_sql(sql_chk)
    conn4 = db.connect(":memory:")
    conn4.register("Employees", df_bad)
    cur4 = conn4.cursor()
    cur4.execute(sql_chk)
    out4 = cur4.to_pandas()
    conn4.close()
    np.testing.assert_array_equal(out4["is_valid"].values.astype(bool), [False, True, False, True])


def test_domain_pattern_gpu_and_redos_guard():
    """Pattern domain runs via GPU torch.isin (regexp_like) and compile-time ReDoS rejects exponential regex."""
    df_valid = pd.DataFrame({
        "id": [1.0, 2.0, 3.0],
        "email": ["Alice@corp.io", "bob.smith@example.org", "carol_99@lab.edu"],
    })
    df_mixed = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "email": ["Alice@corp.io", "not-an-email", "bob@example.com", "bad@@host"],
    })

    sql_pat_strict = """
    DEFINE DOMAIN email_dom AS VARCHAR CHECK (VALUE WITH PATTERN '^[a-z0-9._%+-]+@[a-z0-9.-]+\\.[a-z]{2,}$' CASE INSENSITIVE);
    DEFINE SCHEMA ON Contacts (email email_dom);
    SELECT id, email FROM Contacts
    """
    ul.parse_sql(sql_pat_strict)

    conn1 = db.connect(":memory:")
    conn1.register("Contacts", df_valid)
    cur1 = conn1.cursor()
    cur1.execute(sql_pat_strict)
    _assert_sec2_clean(cur1.get_sql_code())
    out1 = cur1.to_pandas()
    conn1.close()
    assert list(out1["email"]) == ["Alice@corp.io", "bob.smith@example.org", "carol_99@lab.edu"]

    # Strict mode raises DomainViolationError on rows [1, 3]
    conn2 = db.connect(":memory:")
    conn2.register("Contacts", df_mixed)
    cur2 = conn2.cursor()
    cur2.execute(sql_pat_strict)
    with pytest.raises(DomainViolationError) as exc_info:
        cur2.to_pandas()
    conn2.close()
    assert exc_info.value.violating_indices == [1, 3]

    # Filter mode filters cleanly
    sql_pat_filter = """
    CONFIG { domain_mode = 'filter' }
    DEFINE DOMAIN email_dom AS VARCHAR CHECK (VALUE WITH PATTERN '^[a-z0-9._%+-]+@[a-z0-9.-]+\\.[a-z]{2,}$' CASE INSENSITIVE);
    DEFINE SCHEMA ON Contacts (email email_dom);
    SELECT id FROM Contacts
    """
    ul.parse_sql(sql_pat_filter)
    conn3 = db.connect(":memory:")
    conn3.register("Contacts", df_mixed)
    cur3 = conn3.cursor()
    cur3.execute(sql_pat_filter)
    out3 = cur3.to_pandas()
    conn3.close()
    np.testing.assert_allclose(out3["id"].values, [1.0, 3.0])

    # Compile-time ReDoS hazards must be rejected before execution
    for evil_pat in ("^(a+)+$", "^(a*)*b$", "^(a|aa)+$", "a" * 300):
        with pytest.raises(UrsinasCompilerError):
            validate_safe_regex(evil_pat)

    bad_sql = """
    DEFINE DOMAIN bad_dom AS VARCHAR CHECK (VALUE WITH PATTERN '^(a+)+$');
    SELECT id FROM Contacts WHERE CHECK_DOMAIN(email, bad_dom)
    """
    conn_bad = db.connect(":memory:")
    conn_bad.register("Contacts", df_valid)
    cur_bad = conn_bad.cursor()
    with pytest.raises(SystemExit):
        cur_bad.execute(bad_sql)
    conn_bad.close()

    bad_standalone = "SELECT id FROM Contacts WHERE email WITH PATTERN '^([a-z]+)+$'"
    conn_bad2 = db.connect(":memory:")
    conn_bad2.register("Contacts", df_valid)
    cur_bad2 = conn_bad2.cursor()
    with pytest.raises(SystemExit):
        cur_bad2.execute(bad_standalone)
    conn_bad2.close()


def test_domain_membership_in_subquery():
    """Set/table membership domain VALUE IN (SELECT id FROM Users) works in strict and filter modes."""
    df_users = pd.DataFrame({"id": [10.0, 20.0, 30.0]})
    df_orders_ok = pd.DataFrame({"oid": [1.0, 2.0, 3.0], "user_id": [10.0, 30.0, 20.0]})
    df_orders_orphan = pd.DataFrame({"oid": [1.0, 2.0, 3.0], "user_id": [10.0, 99.0, 20.0]})

    sql_strict = """
    DEFINE DOMAIN uid_dom AS INT CHECK (VALUE IN (SELECT id FROM Users));
    DEFINE SCHEMA ON Orders (user_id uid_dom);
    SELECT oid FROM Orders
    """
    ul.parse_sql(sql_strict)

    conn1 = db.connect(":memory:")
    conn1.register("Users", df_users)
    conn1.register("Orders", df_orders_ok)
    cur1 = conn1.cursor()
    cur1.execute(sql_strict)
    _assert_sec2_clean(cur1.get_sql_code())
    out1 = cur1.to_pandas()
    conn1.close()
    np.testing.assert_allclose(out1["oid"].values, [1.0, 2.0, 3.0])

    conn2 = db.connect(":memory:")
    conn2.register("Users", df_users)
    conn2.register("Orders", df_orders_orphan)
    cur2 = conn2.cursor()
    cur2.execute(sql_strict)
    with pytest.raises(DomainViolationError) as exc_info:
        cur2.to_pandas()
    conn2.close()
    assert exc_info.value.violating_indices == [1]

    sql_filter = """
    CONFIG { domain_mode = 'filter' }
    DEFINE DOMAIN uid_dom AS INT CHECK (VALUE IN (SELECT id FROM Users));
    DEFINE SCHEMA ON Orders (user_id uid_dom);
    SELECT oid, user_id FROM Orders
    """
    conn3 = db.connect(":memory:")
    conn3.register("Users", df_users)
    conn3.register("Orders", df_orders_orphan)
    cur3 = conn3.cursor()
    cur3.execute(sql_filter)
    out3 = cur3.to_pandas()
    conn3.close()
    np.testing.assert_allclose(out3["oid"].values, [1.0, 3.0])


def test_domain_differentiable_hinge_training():
    """DEFINE SCHEMA ON a CTE in train mode + DOMAIN_LOSS automatically enforces range constraints."""
    torch.manual_seed(11)
    # Initial outputs x * w start around [-10, 80], violating [17, 60]
    df_in = pd.DataFrame({
        "x": [-2.0, 0.5, 1.0, 2.0, 16.0],
        "target": [25.0, 30.0, 35.0, 45.0, 50.0],
    })
    init_w = torch.tensor([5.0], dtype=torch.float32)

    sql_auto_schema = """
    CONFIG {
        model_mode = 'train', loss_id = 'base_loss', domain_penalty_weight = 5.0,
        optimizer = 'adam', lr = 0.8, epochs = 120, compile_model = False, auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1) w = init_w,
        Optimized Tensor(1, init='zeros') b
    ),
    DEFINE DOMAIN age_dom AS FLOAT CHECK (VALUE BETWEEN 17.0 AND 60.0),
    Predictions AS (
        SELECT inp.x * p.w + p.b AS pred_age, inp.target AS tgt FROM inp
    ),
    DEFINE SCHEMA ON Predictions (pred_age age_dom),
    base_loss AS (
        SELECT 0.01 * mean((pred_age - tgt) * (pred_age - tgt)) AS base_loss FROM Predictions
    )
    SELECT Predictions.pred_age AS pred_age FROM Predictions
    """
    ul.parse_sql(sql_auto_schema)

    conn = db.connect(":memory:")
    conn.register("inp", df_in)
    conn.register("init_w", init_w)
    cur = conn.cursor()
    cur.execute(sql_auto_schema)
    _assert_sec2_clean(cur.get_sql_code())
    model = cur.get_dataframe()

    assert model.loss_history[-1] < model.loss_history[0] * 0.25
    model.eval()
    preds = model.forward(inp=df_in).detach().cpu().numpy().reshape(-1)
    conn.close()
    assert np.all(preds >= 16.5) and np.all(preds <= 60.5), f"Expected predictions near [17, 60], got {preds}"

    # Explicit DOMAIN_LOSS test
    sql_explicit = """
    CONFIG {
        model_mode = 'train', loss_id = 'loss_calc',
        optimizer = 'adam', lr = 0.8, epochs = 100, compile_model = False, auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1) w = init_w,
        Optimized Tensor(1, init='zeros') b
    ),
    DEFINE DOMAIN age_dom AS FLOAT CHECK (VALUE BETWEEN 17.0 AND 60.0),
    Predictions AS (
        SELECT inp.x * p.w + p.b AS pred_age FROM inp
    ),
    loss_calc AS (
        SELECT DOMAIN_LOSS(pred_age, age_dom, 2.0) AS loss_calc FROM Predictions
    )
    SELECT Predictions.pred_age AS pred_age FROM Predictions
    """
    ul.parse_sql(sql_explicit)
    conn2 = db.connect(":memory:")
    conn2.register("inp", df_in)
    conn2.register("init_w", init_w)
    cur2 = conn2.cursor()
    cur2.execute(sql_explicit)
    _assert_sec2_clean(cur2.get_sql_code())
    model2 = cur2.get_dataframe()
    model2.eval()
    preds2 = model2.forward(inp=df_in).detach().cpu().numpy().reshape(-1)
    conn2.close()
    assert model2.loss_history[-1] < 0.05
    assert np.all(preds2 >= 16.5) and np.all(preds2 <= 60.5)


# ---------------------------------------------------------------------------
# 3. Parameterized & Recursive DEFINE RELATION (FROM Call + Predicate Check)
# ---------------------------------------------------------------------------
def test_define_relation_parameterized_and_membership_predicate():
    """DEFINE RELATION supports both FROM Rel(args) table calls and Rel(col1, col2) predicate membership."""
    df_emp = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "dept_id": [10.0, 10.0, 20.0, 20.0],
        "salary": [90000.0, 50000.0, 85000.0, 45000.0],
        "is_mgr": [1.0, 0.0, 1.0, 0.0],
    })
    df_proj = pd.DataFrame({
        "id": [101.0, 102.0],
        "dept_id": [10.0, 20.0],
    })

    # Table-valued parameterized relation call: FROM DeptTeam(65000.0)
    sql_param = """
    DEFINE RELATION DeptTeam(min_sal FLOAT) AS (
        SELECT id, salary FROM Employees WHERE salary >= min_sal
    );
    SELECT dt.id, dt.salary FROM DeptTeam(65000.0) dt
    """
    ul.parse_sql(sql_param)

    conn1 = db.connect(":memory:")
    conn1.register("Employees", df_emp)
    cur1 = conn1.cursor()
    cur1.execute(sql_param)
    _assert_sec2_clean(cur1.get_sql_code())
    out1 = cur1.to_pandas()
    conn1.close()
    active1 = out1[out1["id"] > 0.0]
    np.testing.assert_allclose(active1["id"].values, [1.0, 3.0])

    # Relational join + membership predicate Manager(e.id, 101)
    sql_pred = """
    DEFINE RELATION Manager(emp_id INT, proj_id INT) AS (
        SELECT e.id AS emp_id, p.id AS proj_id
        FROM Employees e
        JOIN Projects p ON e.dept_id = p.dept_id
        WHERE e.is_mgr = 1.0
    );
    SELECT e.id, Manager(e.id, 101.0) AS leads_101
    FROM Employees e
    WHERE Manager(e.id, 101.0) OR e.id = 2.0
    """
    ul.parse_sql(sql_pred)

    conn2 = db.connect(":memory:")
    conn2.register("Employees", df_emp)
    conn2.register("Projects", df_proj)
    cur2 = conn2.cursor()
    cur2.execute(sql_pred)
    _assert_sec2_clean(cur2.get_sql_code())
    out2 = cur2.to_pandas()
    conn2.close()

    # Emp 1 manages proj 101; emp 2 satisfies e.id = 2.0 (leads_101=False); emp 3 manages proj 102 (not 101)
    active2 = out2[out2["id"] > 0.0]
    np.testing.assert_allclose(active2["id"].values, [1.0, 2.0])
    np.testing.assert_array_equal(active2["leads_101"].values.astype(bool), [True, False])


def test_define_relation_bounded_recursive_reachability():
    """Recursive DEFINE RELATION with MAX_DEPTH K computes exact transitive reachability & predicate membership."""
    # Directed graph with cycle 3 -> 4 -> 5 -> 3 and node 1 -> 2 -> 3 -> 4 -> 5
    df_edges = pd.DataFrame({
        "src": [1.0, 2.0, 3.0, 4.0, 5.0],
        "dst": [2.0, 3.0, 4.0, 5.0, 3.0],
    })
    df_nodes = pd.DataFrame({"id": [1.0, 2.0, 3.0, 4.0, 5.0, 99.0]})

    # MAX_DEPTH 2 => paths up to 1 + 2 = 3 hops from src=1: reaches {2 (1 hop), 3 (2 hops), 4 (3 hops)}, NOT 5 or 99
    sql = """
    DEFINE RELATION Reachable(src INT, dst INT) AS (
        SELECT src, dst FROM Edges
        UNION
        SELECT r.src AS src, e.dst AS dst
        FROM Reachable r
        JOIN Edges e ON r.dst = e.src
    ) MAX_DEPTH 2;
    SELECT n.id FROM Nodes n WHERE Reachable(1.0, n.id)
    """
    ul.parse_sql(sql)

    conn = db.connect(":memory:")
    conn.register("Edges", df_edges)
    conn.register("Nodes", df_nodes)
    cur = conn.cursor()
    cur.execute(sql)
    _assert_sec2_clean(cur.get_sql_code())
    out = cur.to_pandas()
    conn.close()

    active_ids = sorted(out[out["id"] > 0.0]["id"].tolist())
    np.testing.assert_allclose(active_ids, [2.0, 3.0, 4.0])


def test_grammars_remain_byte_identical_after_phase2():
    """Confirm Phase 2 required zero grammar drift and both .lark files are byte-identical."""
    root = Path(__file__).resolve().parents[2]
    top_lark = (root / "ursinasql.lark").read_bytes()
    pkg_lark = (root / "ursina_sql" / "ursinasql.lark").read_bytes()
    assert hashlib.sha256(top_lark).hexdigest() == hashlib.sha256(pkg_lark).hexdigest()
