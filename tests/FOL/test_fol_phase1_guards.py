"""
Plan 43 — Phase 1 Tests: Grammar Guards, Pure Declarative Scoping & Compiler Safety Rails.

Covers GUARD-01 through GUARD-04:
  - GUARD-01: Immutable LET scoping in WITH and top-level preamble; rejection of mutable/duplicate
    LET rebinding and post-query declarations.
  - GUARD-02: Synced root & package ursinasql.lark SHA256, MCTS grammar validation (strict_schema_slots,
    branching <= 12), and lossless SQL -> AST -> SQL roundtrip across all new FOL productions
    in both Lark and SQLGlot.
  - GUARD-03: Truth-type lattice annotation, implicit FUZZY -> BOOL rejection in crisp WHERE / HAVING /
    IF / CASE WHEN (with explicit CAST / DEFUZZIFY / SOFT WHERE allowed), and optimizer BOOL-only
    simplification halting cleanly at FUZZY boundaries.
  - GUARD-04: Dependency DAG cycle detection (rejecting unbounded cycles and any cycle in LET/FUNCTION/DOMAIN,
    allowing bounded MAX_DEPTH K in [1, 256]), Cartesian-join quantifier DoS guard (ON / DOMAIN / CROSS_OK),
    quantifier nesting bound (MAX_QUANTIFIER_DEPTH = 4), AST node budget (MAX_EXPANDED_AST_NODES = 25000),
    and SEC-2/SEC-5 compliant single-underscore CTE names.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import pytest
import sqlglot

from ursina_sql.executor import _validate_body_lines
from ursina_sql.fol_lowering import (
    MAX_EXPANDED_AST_NODES,
    MAX_QUANTIFIER_DEPTH,
    allocate_fol_cte_name,
    validate_fol_guards,
)
from ursina_sql.fol_types import TruthType, annotate_truth_types, get_truth_type
from ursina_sql.language import parse_sql
from ursina_sql.optimizer import optimize_query_sql, verify_roundtrip_fidelity
from ursina_sql.shape_inference import UrsinasCompilerError
from ursina_sql.total_core_lowering import lower_total_core
from ursina_sql.ursinasqlv2 import UrsinaSQL
from validate_mcts_grammar import MCTSGrammarValidator

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ROOT_LARK = REPO_ROOT / "ursinasql.lark"
PKG_LARK = REPO_ROOT / "ursina_sql" / "ursinasql.lark"


# ---------------------------------------------------------------------------
# GUARD-02: Grammar Sync, MCTS Reversibility & Lossless Roundtrip
# ---------------------------------------------------------------------------


def test_grammar_files_sha256_sync_and_mcts_constraints():
    root_hash = hashlib.sha256(ROOT_LARK.read_bytes()).hexdigest()
    pkg_hash = hashlib.sha256(PKG_LARK.read_bytes()).hexdigest()
    assert root_hash == pkg_hash, "Root and package ursinasql.lark files must be byte-identical."

    for strict_slots in (False, True):
        report = MCTSGrammarValidator(
            strict_schema_slots=strict_slots,
            max_branching_factor=12,
            start_symbol="start",
        ).validate_file(ROOT_LARK)
        assert report.passed, report.format_text()
        assert len(report.errors) == 0, report.format_text()
        assert len(report.warnings) == 0, report.format_text()
        assert report.metrics["max_rule_branching_factor"] <= 12


@pytest.mark.parametrize(
    "sql_query",
    [
        "SELECT * FROM Students s WHERE FOR ALL (r.score > 50 USING Rapport r ON s.id = r.student_id)",
        "SELECT * FROM Students s WHERE THERE EXISTS (r.score < 50 USING Rapport r ON s.id = r.student_id)",
        "SELECT * FROM Employees e WHERE FOR ALL (Salaries s ON s.employee_id = e.id : s.amount > 50000)",
        "SELECT * FROM Employees e WHERE THERE EXISTS (Projects p CROSS_OK : p.budget > 10000)",
        "SELECT (a > 0 IFF b > 0) AS eq_res FROM tbl",
        "SELECT * FROM Employees WHERE NOT TRUE(a > 0) AND NOT FALSE(b > 0)",
        "WITH LET thresh AS FLOAT = 50000.0 SELECT * FROM Employees WHERE salary > thresh",
        "LET x AS FLOAT = 100.0; DEFINE DOMAIN age AS INT CHECK (VALUE BETWEEN 17 AND 60); SELECT * FROM Employees",
        "DEFINE DOMAIN email_d AS VARCHAR(255) CHECK (VALUE WITH PATTERN '^[A-Za-z]+$' CASE INSENSITIVE); SELECT * FROM users",
        "DEFINE DOMAIN user_d AS INT CHECK (VALUE IN (SELECT user_id FROM users)); SELECT * FROM users",
        "DEFINE DOMAIN EmpDom AS (SELECT * FROM Employees); SELECT * FROM EmpDom",
        "DEFINE DOMAIN age_dom AS INT CHECK (VALUE BETWEEN 17 AND 60); DEFINE SCHEMA ON Employees (employee_id INT, age age_dom, score FUZZY); SELECT * FROM Employees",
        "WITH DEFINE DOMAIN age_dom AS INT CHECK (VALUE BETWEEN 17 AND 60), DEFINE SCHEMA ON Employees (age age_dom) SELECT * FROM Employees",
        "DEFINE RELATION Manager(employee_id INT, project_id INT) AS (SELECT Employees.id, Projects.id FROM Employees JOIN Projects ON Employees.id = Projects.manager_id); SELECT * FROM Employees",
        "DEFINE RELATION Reach(src INT, dst INT) AS (SELECT src, dst FROM Edges) MAX_DEPTH 8; SELECT * FROM Reach",
        "DEFINE PREDICATE InRange(x FLOAT, lo FLOAT, hi FLOAT) AS (x >= lo AND x <= hi) MAX_DEPTH 4; SELECT * FROM Employees WHERE InRange(age, 18.0, 60.0)",
        "DEFINE PREDICATE HasHigh(employee_id INT) AS (SELECT * FROM Salaries WHERE employee_id = Salaries.employee_id AND Salaries.amount > 50000); SELECT * FROM Employees",
        "SELECT CAST(a > 0.5 AS FUZZY AT 0.2) AS f, CAST(b AS BOOL AT 0.7) AS crisp FROM tbl",
    ],
)
def test_fol_productions_lossless_roundtrip_lark_and_sqlglot(sql_query: str):
    assert parse_sql(sql_query) is not None, f"Lark failed to parse: {sql_query}"
    ast1 = sqlglot.parse_one(sql_query, read=UrsinaSQL)
    roundtrip_sql = ast1.sql(dialect=UrsinaSQL)
    assert parse_sql(roundtrip_sql) is not None, f"Lark failed on roundtripped SQL: {roundtrip_sql}"
    ast2 = sqlglot.parse_one(roundtrip_sql, read=UrsinaSQL)
    assert ast1 == ast2, f"SQLGlot bijection failed:\n  Orig: {sql_query}\n  Round: {roundtrip_sql}"


@pytest.mark.parametrize(
    "legacy_rejected_sql",
    [
        "DECLARE DOMAIN age AS INT CHECK (VALUE BETWEEN 17 AND 60); SELECT * FROM Employees",
        "CREATE DOMAIN age AS INT CHECK (VALUE BETWEEN 17 AND 60); SELECT * FROM Employees",
        "CREATE TABLE Employees (id INT, age INT); SELECT * FROM Employees",
        "DEFINE TABLE Employees (id INT, age INT); SELECT * FROM Employees",
    ],
)
def test_strict_define_only_rejects_declare_create_and_create_table(legacy_rejected_sql: str):
    with pytest.raises(Exception):
        parse_sql(legacy_rejected_sql)


# ---------------------------------------------------------------------------
# GUARD-01: Pure Declarative Core Scoping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sql",
    [
        "WITH LET x AS FLOAT = 1.0, LET x AS FLOAT = 2.0 SELECT * FROM tbl WHERE tbl.v > x",
        "LET x AS FLOAT = 1.0; LET x AS FLOAT = 2.0; SELECT * FROM tbl",
        "LET x AS FLOAT = 1.0; WITH LET x AS FLOAT = 2.0 SELECT * FROM tbl",
        "SELECT * FROM tbl; LET x AS FLOAT = 1.0",
        "DEFINE PREDICATE P(x INT) AS (x > 0); DEFINE PREDICATE P(x INT) AS (x < 0); SELECT * FROM tbl",
        "DEFINE SCHEMA ON Employees (age INT); DEFINE SCHEMA ON Employees (score FLOAT); SELECT * FROM Employees",
    ],
)
def test_guard01_rejects_mutable_rebinding_and_post_query_declarations(bad_sql: str):
    ast = sqlglot.parse_one(bad_sql, read=UrsinaSQL)
    with pytest.raises(UrsinasCompilerError):
        lower_total_core(ast, query_str=bad_sql)


# ---------------------------------------------------------------------------
# GUARD-03: Truth-Type Lattice & Optimizer Boundary Soundness
# ---------------------------------------------------------------------------


def test_guard03_truth_type_inference_and_widening():
    q = (
        "SELECT "
        "(a > 5) AS crisp_b, "
        "(a > 5)::FUZZY@0.2 AS smooth_f, "
        "((a > 5) AND (a IS high)) AS mixed_f, "
        "CAST((a IS high) AS BOOL AT 0.7) AS alpha_cut_b, "
        "FOR ALL (r.score > 50 USING Rapport r ON t.id = r.sid) AS q_crisp, "
        "THERE EXISTS (r.txt IS vip USING Rapport r ON t.id = r.sid) AS q_fuzzy "
        "FROM tbl t"
    )
    ast = sqlglot.parse_one(q, read=UrsinaSQL)
    tt_map = annotate_truth_types(ast)
    # Ensure annotate_truth_types never injects metadata into node.args
    for node in ast.walk():
        assert "truth_type" not in node.args

    projs = {p.alias: p.this for p in ast.expressions}
    assert get_truth_type(projs["crisp_b"], tt_map) == TruthType.BOOL
    assert get_truth_type(projs["smooth_f"], tt_map) == TruthType.FUZZY
    assert get_truth_type(projs["mixed_f"], tt_map) == TruthType.FUZZY
    assert get_truth_type(projs["alpha_cut_b"], tt_map) == TruthType.BOOL
    assert get_truth_type(projs["q_crisp"], tt_map) == TruthType.BOOL
    assert get_truth_type(projs["q_fuzzy"], tt_map) == TruthType.FUZZY


@pytest.mark.parametrize(
    "bad_boundary_sql",
    [
        "SELECT * FROM t WHERE t.a IS high",
        "SELECT * FROM t WHERE (t.a > 5) AND (t.b IS high)",
        "SELECT * FROM t GROUP BY t.grp HAVING (t.x IS high)",
        "SELECT CASE WHEN (t.x IS high) THEN 1.0 ELSE 0.0 END AS out FROM t",
        "SELECT IF(t.x IS high, 1.0, 0.0) AS out FROM t",
        "SELECT * FROM t WHERE THERE EXISTS (r.txt IS vip USING Rapport r ON t.id = r.sid)",
    ],
)
def test_guard03_rejects_implicit_fuzzy_to_bool_in_crisp_slots(bad_boundary_sql: str):
    ast = sqlglot.parse_one(bad_boundary_sql, read=UrsinaSQL)
    with pytest.raises(UrsinasCompilerError, match="FUZZY -> BOOL"):
        validate_fol_guards(ast, query_str=bad_boundary_sql)


@pytest.mark.parametrize(
    "valid_boundary_sql",
    [
        "SELECT * FROM t WHERE CAST(t.a IS high AS BOOL AT 0.5)",
        "SELECT * FROM t WHERE DEFUZZIFY(t.a IS high, 0.5)",
        "SELECT * FROM t SOFT WHERE t.a IS high",
        "SELECT SOFT IF t.x IS high THEN 1.0 ELSE 0.0 END AS out FROM t",
        "SELECT SOFT CASE WHEN t.x IS high THEN 1.0 ELSE 0.0 END AS out FROM t",
        "SELECT * FROM t WHERE t.name IS SIMILAR TO 'urgent' WITH HARD TRESHOLD 0.7",
    ],
)
def test_guard03_allows_explicit_defuzzify_and_soft_clauses(valid_boundary_sql: str):
    ast = sqlglot.parse_one(valid_boundary_sql, read=UrsinaSQL)
    meta = validate_fol_guards(ast, query_str=valid_boundary_sql)
    assert meta["ast_node_count"] > 0


def test_guard03_optimizer_simplifies_bool_but_never_corrupts_fuzzy():
    # Classical Boolean identities simplify cleanly and preserve roundtrip fidelity
    bool_cases = [
        ("SELECT (a > 5) AND NOT (a > 5) AS x FROM t", "SELECT FALSE AS x FROM t"),
        ("SELECT (a > 5) OR NOT (a > 5) AS x FROM t", "SELECT TRUE AS x FROM t"),
        ("SELECT (a > 5) AND (a > 5) AS x FROM t", "SELECT a > 5 AS x FROM t"),
        ("SELECT NOT (NOT (a > 5)) AS x FROM t", "SELECT a > 5 AS x FROM t"),
    ]
    for raw_sql, expected_sql in bool_cases:
        opt_res = optimize_query_sql(raw_sql)
        assert opt_res.is_roundtrip_stable is True
        assert sqlglot.parse_one(str(opt_res), read=UrsinaSQL) == sqlglot.parse_one(expected_sql, read=UrsinaSQL), (
            f"Expected {expected_sql}, got {str(opt_res)}"
        )

    # Fuzzy formulas must NEVER collapse via LEM / LNC / idempotence / double-negation
    fuzzy_queries = [
        "SELECT (a IS high) AND NOT (a IS high) AS x FROM t",
        "SELECT (a IS high) OR NOT (a IS high) AS x FROM t",
        "SELECT (a IS high) AND (a IS high) AS x FROM t",
        "SELECT CAST(a > 5 AS FUZZY AT 0.2) AND NOT CAST(a > 5 AS FUZZY AT 0.2) AS x FROM t",
        "SELECT NOT (NOT (a IS high)) AS x FROM t",
    ]
    for fq in fuzzy_queries:
        opt_res = optimize_query_sql(fq)
        assert opt_res.is_roundtrip_stable is True
        ok, err = verify_roundtrip_fidelity(fq)
        assert ok, err
        # Fuzzy AST remains strictly preserved without collapsing to TRUE/FALSE/single operand
        assert str(opt_res).strip() == fq.strip()


# ---------------------------------------------------------------------------
# GUARD-04: Cycle Detection, Cartesian Quantifier Guard, Depth & SEC-2/SEC-5
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cyclic_sql",
    [
        "DEFINE PREDICATE SelfRec(x INT) AS (x > 0 AND SelfRec(x)); SELECT * FROM t",
        "DEFINE PREDICATE Ping(x INT) AS (Pong(x)); DEFINE PREDICATE Pong(y INT) AS (Ping(y)); SELECT * FROM t",
        "DEFINE RELATION Reach(s INT, d INT) AS (SELECT s, d FROM Edges UNION ALL SELECT r.s, e.d FROM Reach r JOIN Edges e ON r.d = e.s); SELECT * FROM Reach",
        "LET a AS INT = b + 1; LET b AS INT = a + 1; SELECT * FROM t",
        "LET bad_rec AS INT = P(1); DEFINE PREDICATE P(x INT) AS (x > bad_rec) MAX_DEPTH 4; SELECT * FROM t",
        "DEFINE PREDICATE ZeroDepth(x INT) AS (x > 0 AND ZeroDepth(x)) MAX_DEPTH 0; SELECT * FROM t",
        "DEFINE PREDICATE HugeDepth(x INT) AS (x > 0 AND HugeDepth(x)) MAX_DEPTH 999; SELECT * FROM t",
    ],
)
def test_guard04_rejects_unbounded_cycles_and_invalid_max_depth(cyclic_sql: str):
    ast = sqlglot.parse_one(cyclic_sql, read=UrsinaSQL)
    with pytest.raises(UrsinasCompilerError):
        validate_fol_guards(ast, query_str=cyclic_sql)


def test_guard04_allows_bounded_recursive_predicate_and_self_wrapping_domain():
    bounded_sql = (
        "DEFINE DOMAIN Edges AS (SELECT * FROM Edges); "
        "DEFINE RELATION Reach(s INT, d INT) AS "
        "(SELECT s, d FROM Edges UNION ALL SELECT r.s, e.d FROM Reach r JOIN Edges e ON r.d = e.s) MAX_DEPTH 8; "
        "SELECT * FROM Reach"
    )
    ast = sqlglot.parse_one(bounded_sql, read=UrsinaSQL)
    meta = validate_fol_guards(ast, query_str=bounded_sql)
    assert "edges" in meta["domains"]
    assert "reach" in meta["callable_specs"]


def test_define_schema_on_guards_truth_types_and_domain_refs():
    # Undeclared domain reference in DEFINE SCHEMA ON must fail at compile time
    bad_dom_sql = "DEFINE SCHEMA ON Employees (age missing_dom); SELECT * FROM Employees"
    with pytest.raises(UrsinasCompilerError, match="Undefined domain 'missing_dom'"):
        validate_fol_guards(sqlglot.parse_one(bad_dom_sql, read=UrsinaSQL), query_str=bad_dom_sql)

    # FUZZY column declared via DEFINE SCHEMA ON triggers GUARD-03 in crisp WHERE (even through alias + domain)
    fuzzy_schema_bad = (
        "DEFINE DOMAIN risk_dom AS FUZZY; "
        "DEFINE SCHEMA ON Customers (risk risk_dom); "
        "SELECT * FROM Customers c WHERE c.risk"
    )
    with pytest.raises(UrsinasCompilerError, match="FUZZY -> BOOL"):
        validate_fol_guards(sqlglot.parse_one(fuzzy_schema_bad, read=UrsinaSQL), query_str=fuzzy_schema_bad)

    # Valid with SOFT WHERE or explicit CAST(... AS BOOL AT 0.5)
    for ok_sql in (
        "DEFINE DOMAIN risk_dom AS FUZZY; DEFINE SCHEMA ON Customers (risk risk_dom); SELECT * FROM Customers c SOFT WHERE c.risk",
        "DEFINE DOMAIN risk_dom AS FUZZY; DEFINE SCHEMA ON Customers (risk risk_dom); SELECT * FROM Customers c WHERE CAST(c.risk AS BOOL AT 0.5)",
    ):
        meta = validate_fol_guards(sqlglot.parse_one(ok_sql, read=UrsinaSQL), query_str=ok_sql)
        assert "customers" in meta["schemas"]
        assert "risk_dom" in meta["domains"]


def test_guard04_cartesian_quantifier_guard():
    # Reject unjoined quantifiers over arbitrary tables
    for bad_q in (
        "SELECT * FROM Students s WHERE FOR ALL (r.score > 50 USING Rapport r)",
        "SELECT * FROM Students s WHERE THERE EXISTS (Projects p : p.budget > 100)",
    ):
        ast = sqlglot.parse_one(bad_q, read=UrsinaSQL)
        with pytest.raises(UrsinasCompilerError, match="Cartesian"):
            validate_fol_guards(ast, query_str=bad_q)

    # Allow when ON condition, DEFINE DOMAIN, or explicit CROSS_OK is supplied
    for good_q in (
        "SELECT * FROM Students s WHERE FOR ALL (r.score > 50 USING Rapport r ON s.id = r.student_id)",
        "DEFINE DOMAIN ScoreDom AS INT CHECK (VALUE BETWEEN 0 AND 100); SELECT * FROM Students s WHERE FOR ALL (ScoreDom d : d > 10)",
        "SELECT * FROM Students s WHERE THERE EXISTS (Projects p CROSS_OK : p.budget > 100)",
    ):
        ast = sqlglot.parse_one(good_q, read=UrsinaSQL)
        validate_fol_guards(ast, query_str=good_q)


def test_guard04_quantifier_nesting_depth_limit():
    def _nested_quant(depth: int) -> str:
        inner = "t0.x > 0"
        for d in range(depth, 0, -1):
            tbl = f"T{d}"
            al = f"t{d}"
            prev_al = f"t{d - 1}"
            inner = f"FOR ALL ({inner} USING {tbl} {al} ON {al}.id = {prev_al}.id)"
        return f"SELECT * FROM T0 t0 WHERE {inner}"

    assert MAX_QUANTIFIER_DEPTH == 4
    ok_sql = _nested_quant(4)
    meta = validate_fol_guards(sqlglot.parse_one(ok_sql, read=UrsinaSQL), query_str=ok_sql)
    assert meta["max_quantifier_depth"] == 4

    bad_sql = _nested_quant(5)
    with pytest.raises(UrsinasCompilerError, match="Quantifier nesting depth"):
        validate_fol_guards(sqlglot.parse_one(bad_sql, read=UrsinaSQL), query_str=bad_sql)


def test_guard04_ast_node_budget_and_sec_cte_naming():
    # Hygienic CTE name allocation must pass SEC-2/SEC-5 _validate_body_lines with zero dunders
    used = set()
    names = [allocate_fol_cte_name("__bad__prefix!!", used) for _ in range(3)]
    assert names == ["_fol_bad_prefix_0", "_fol_bad_prefix_1", "_fol_bad_prefix_2"]
    for nm in names:
        assert not nm.startswith("__") and "__" not in nm
        _validate_body_lines(f"{nm} = df_0")

    # AST node budget rejection (> MAX_EXPANDED_AST_NODES)
    big_sum = " + ".join(["1"] * (MAX_EXPANDED_AST_NODES // 2 + 50))
    big_sql = f"SELECT ({big_sum}) AS total FROM t"
    big_ast = sqlglot.parse_one(big_sql, read=UrsinaSQL)
    with pytest.raises(UrsinasCompilerError, match="MAX_EXPANDED_AST_NODES"):
        validate_fol_guards(big_ast, query_str=big_sql)
