"""Verified Layer 2 documentation examples: First-Order Logic (FOL) & Fuzzy T-Norms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ursinas_dbapi as db
from tests.doc_registry import doc_example


@doc_example(
    id="layer2.let_and_domain_validation",
    layer="layer2_fol",
    section="tutorials/layer2",
    title="Immutable LET Bindings & DEFINE DOMAIN Filtering",
    order=10,
    grammar_rules=["let_expr", "define_domain_stmt"],
    symbols=["connect"],
    summary="Bind pure scalar constants with LET and enforce typed column bounds with DEFINE DOMAIN.",
)
def test_doc_layer2_let_and_domain_validation():
    # --8<-- [start:code]
    df_emp = pd.DataFrame({
        "emp_id": [1.0, 2.0, 3.0, 4.0],
        "age": [16.0, 29.0, 52.0, 67.0],
        "salary": [42000.0, 75000.0, 91000.0, 88000.0],
    })
    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)

    # --8<-- [start:sql]
    sql = """
    CONFIG { domain_mode = 'filter' }
    LET min_sal AS FLOAT = 50000.0;
    DEFINE DOMAIN adult_age AS INT CHECK (VALUE BETWEEN 18 AND 65);
    DEFINE SCHEMA ON Employees (age adult_age);
    SELECT emp_id, salary
    FROM Employees
    WHERE salary >= min_sal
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
    id="layer2.define_predicate_implies_iff",
    layer="layer2_fol",
    section="tutorials/layer2",
    title="Compliance Rules with DEFINE PREDICATE, IMPLIES, and IFF",
    order=20,
    grammar_rules=["define_predicate_stmt", "implies_expr", "equivalent_expr"],
    symbols=["connect"],
    summary="Express composable boolean predicates and audit high-value wire compliance via IMPLIES.",
)
def test_doc_layer2_define_predicate_implies_iff():
    # --8<-- [start:code]
    df_wires = pd.DataFrame({
        "wire_id": [1.0, 2.0, 3.0, 4.0],
        "amount": [5000.0, 25000.0, 40000.0, 12000.0],
        "approved": [0.0, 1.0, 0.0, 1.0],
    })
    conn = db.connect(":memory:")
    conn.register("Wires", df_wires)

    # --8<-- [start:sql]
    sql = """
    DEFINE PREDICATE HighValue(amt FLOAT) AS (amt >= 10000.0);
    DEFINE PREDICATE IsApproved(flag FLOAT) AS (flag >= 0.5);
    SELECT wire_id,
           (HighValue(amount) IMPLIES IsApproved(approved)) AS compliant,
           (HighValue(amount) IFF IsApproved(approved)) AS exact_match
    FROM Wires
    """
    # --8<-- [end:sql]
    cur = conn.cursor()
    cur.execute(sql)
    out = cur.to_pandas()
    conn.close()
    # --8<-- [end:code]

    assert [bool(v) for v in out["compliant"].tolist()] == [True, True, False, True]
    assert [bool(v) for v in out["exact_match"].tolist()] == [True, True, False, True]


@doc_example(
    id="layer2.define_recursive_relation",
    layer="layer2_fol",
    section="tutorials/layer2",
    title="Logistics Reachability via Bounded Recursive DEFINE RELATION",
    order=30,
    grammar_rules=["define_relation_stmt"],
    symbols=["connect"],
    summary="Compute multi-hop warehouse connectivity safely in polynomial time using MAX_DEPTH.",
)
def test_doc_layer2_define_recursive_relation():
    # --8<-- [start:code]
    df_routes = pd.DataFrame({
        "src": [1.0, 2.0, 3.0, 4.0],
        "dst": [2.0, 3.0, 4.0, 2.0],  # cycle 2 -> 3 -> 4 -> 2
    })
    df_warehouses = pd.DataFrame({"wh_id": [1.0, 2.0, 3.0, 4.0, 99.0]})

    conn = db.connect(":memory:")
    conn.register("ShippingRoutes", df_routes)
    conn.register("Warehouses", df_warehouses)

    # --8<-- [start:sql]
    sql = """
    DEFINE RELATION CanReach(src INT, dst INT) AS (
        SELECT src, dst FROM ShippingRoutes
        UNION
        SELECT r.src AS src, s.dst AS dst
        FROM CanReach r
        JOIN ShippingRoutes s ON r.dst = s.src
    ) MAX_DEPTH 3;
    SELECT w.wh_id AS wh_id
    FROM Warehouses w
    WHERE CanReach(1.0, w.wh_id)
    """
    # --8<-- [end:sql]
    cur = conn.cursor()
    cur.execute(sql)
    out = cur.to_pandas()
    conn.close()
    # --8<-- [end:code]

    reached = sorted(out[out["wh_id"] > 0.0]["wh_id"].tolist())
    assert reached == [2.0, 3.0, 4.0]


@doc_example(
    id="layer2.quantifiers_for_all_exists",
    layer="layer2_fol",
    section="tutorials/layer2",
    title="Universal & Existential Quantifiers (FOR ALL / THERE EXISTS)",
    order=40,
    grammar_rules=["for_all_expr", "there_exists_expr", "fol_quant_guard"],
    symbols=["connect"],
    summary="Aggregate across related records cleanly with vacuous FOR ALL semantics and CROSS_OK safety.",
)
def test_doc_layer2_quantifiers_for_all_exists():
    # --8<-- [start:code]
    df_depts = pd.DataFrame({"id": [10.0, 20.0, 30.0]})
    df_emp = pd.DataFrame({
        "dept_id": [10.0, 10.0, 20.0, 20.0],
        "salary": [62000.0, 74000.0, 80000.0, 41000.0],
    })
    df_proj = pd.DataFrame({"budget": [25000.0, 150000.0]})

    conn = db.connect(":memory:")
    conn.register("Depts", df_depts)
    conn.register("Employees", df_emp)
    conn.register("Projects", df_proj)

    # --8<-- [start:sql]
    sql = """
    SELECT
        d.id AS dept_id,
        FOR ALL (Employees e ON e.dept_id = d.id : e.salary >= 50000.0) AS all_well_paid,
        THERE EXISTS (Projects p CROSS_OK : p.budget >= 100000.0) AS has_flagship_project
    FROM Depts d
    """
    # --8<-- [end:sql]
    cur = conn.cursor()
    cur.execute(sql)
    out = cur.to_pandas().sort_values("dept_id")
    conn.close()
    # --8<-- [end:code]

    # Dept 10: all >= 50k (True); Dept 20: one 41k (False); Dept 30: empty vacuous True
    assert [bool(v) for v in out["all_well_paid"].tolist()] == [True, False, True]
    assert all(bool(v) for v in out["has_flagship_project"].tolist())


@doc_example(
    id="layer2.fuzzy_fol_and_guard03",
    layer="layer2_fol",
    section="tutorials/layer2",
    title="Differentiable Fuzzy FOL & GUARD-03 Explicit Alpha-Cuts",
    order=50,
    grammar_rules=["config_expr", "cast_bool_declaration"],
    symbols=["connect"],
    summary="Compute graded truth values in [0, 1] and cross safely back to crisp BOOL using CAST(... AS BOOL AT tau).",
)
def test_doc_layer2_fuzzy_fol_and_guard03():
    # --8<-- [start:code]
    df_tx = pd.DataFrame({"tx_id": [1.0, 2.0, 3.0], "risk_logit": [-2.0, 0.1, 2.5]})
    conn = db.connect(":memory:")
    conn.register("Tx", df_tx)

    # --8<-- [start:sql]
    sql = """
    CONFIG { logic_mode = 'product', quantifier_mode = 'pmean' }
    DEFINE PREDICATE Risky(z FLOAT) AS (sigmoid(z));
    SELECT tx_id,
           Risky(risk_logit)::FUZZY AS risk_score,
           CAST(Risky(risk_logit) AS BOOL AT 0.5) AS flag_alert
    FROM Tx
    """
    # --8<-- [end:sql]
    cur = conn.cursor()
    cur.execute(sql)
    out = cur.to_pandas()
    conn.close()
    # --8<-- [end:code]

    assert all(0.0 <= float(s) <= 1.0 for s in out["risk_score"].tolist())
    assert [bool(f) for f in out["flag_alert"].tolist()] == [False, True, True]
