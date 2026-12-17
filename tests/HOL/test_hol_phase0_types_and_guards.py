"""
Plan 43b — HOL Phase 0 Tests: Arrow Type System, Grammar Extensions & Strong-Normalization Guards.

Covers:
  - Byte-identical root & package `ursinasql.lark` SHA256 sync and MCTS grammar constraints (<= 12 branching, 0 warnings)
  - Lossless Lark & SQLGlot roundtrip across all Phase 0 HOL grammar productions (including plain column `lambda`)
  - Strict DEFINE-only enforcement (rejects DECLARE TYPE / DECLARE FUNCTION / CREATE TYPE / CREATE FUNCTION)
  - HOL-01: Acyclic & non-duplicate `DEFINE TYPE` aliases
  - HOL-02: Bounded recursion (`MAX_DEPTH K` in [1, 256]) on `DEFINE FUNCTION`
  - HOL-03: Anti-Y-combinator self-application (`f(f)`) rejection
  - HOL-04: Rejection of unapplied callables / lambdas / partial calls escaping into `SELECT`
  - HOL-05: GUARD-03 truth-lattice boundary enforcement across HOL arrow parameters and `RETURNS BOOL`
  - HOL-06: Callable arity, HO argument kind/arity, and finite HO quantifier family validation
  - `CallableRegistry.from_ast` & `HolTypeEnv` unit checks
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import pytest
import sqlglot

from ursina_sql.fol_lowering import validate_fol_guards
from ursina_sql.fol_types import CallableRegistry, TruthType
from ursina_sql.hol_types import (
    ArrowType,
    BaseHolType,
    HolTypeEnv,
    TypeVar,
    parse_ast_hol_type,
    validate_hol_guards,
)
from ursina_sql.language import parse_sql
from ursina_sql.shape_inference import UrsinasCompilerError
from ursina_sql.ursinasqlv2 import UrsinaSQL
from validate_mcts_grammar import MCTSGrammarValidator

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ROOT_LARK = REPO_ROOT / "ursinasql.lark"
PKG_LARK = REPO_ROOT / "ursina_sql" / "ursinasql.lark"


def _validate(sql: str):
    ast = sqlglot.parse_one(sql, read=UrsinaSQL)
    return validate_fol_guards(ast, query_str=sql)


# ---------------------------------------------------------------------------
# 1. Grammar Sync, MCTS Reversibility & Lossless HOL Roundtrip
# ---------------------------------------------------------------------------


def test_hol_grammar_sha256_sync_and_mcts_constraints():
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
        "DEFINE TYPE T; SELECT 1",
        "DEFINE TYPE Score AS NUMERIC; SELECT 1",
        "DEFINE TYPE NumPred AS PREDICATE(NUMERIC); SELECT 1",
        "DEFINE TYPE Mapper AS FUNCTION(NUMERIC) RETURNS NUMERIC; SELECT 1",
        "DEFINE TYPE PairRel AS RELATION(INT, INT); SELECT 1",
        (
            "DEFINE FUNCTION MakeAdder(bias NUMERIC) RETURNS FUNCTION(NUMERIC) RETURNS NUMERIC "
            "AS (LAMBDA (x NUMERIC) -> x + bias); "
            "SELECT MakeAdder(10.0)(5.0)"
        ),
        "DEFINE FUNCTION Identity<T>(x T) RETURNS T AS (x); SELECT Identity(42)",
        (
            "DEFINE PREDICATE ApplyPred<T>(p PREDICATE(T), x T) AS (p(x)); "
            "SELECT ApplyPred(LAMBDA (v) -> v > 50000, salary) FROM Employees"
        ),
        (
            "DEFINE RELATION PairMatch<T>(r RELATION(T, T), a T, b T) "
            "AS (SELECT a, b FROM Pairs WHERE r(a, b)); "
            "SELECT * FROM PairMatch"
        ),
        "SELECT (LAMBDA (x, y) -> x + y)(3, 4)",
        "SELECT (LAMBDA (x) x > 50000)(salary) FROM Employees",
        "SELECT FOR ALL P IN (IsSenior, IsFullTime) : (P(emp_id)) FROM Employees",
        "SELECT THERE EXISTS R IN (DirectMgr, Mentor) : (R(a, b)) FROM Pairs",
        "SELECT * FROM Employees WHERE FOR ALL (PREDICATE P IN (IsSenior, IsFullTime) : P(emp_id))",
        "SELECT * FROM Pairs WHERE THERE EXISTS (RELATION R IN (DirectMgr, Mentor) : R(a, b))",
        "SELECT CAST(FOR ALL P IN (IsSenior, IsFullTime) : (P(emp_id)) AS BOOL AT 0.8) FROM Employees",
        "WITH DEFINE TYPE Score AS NUMERIC, DEFINE FUNCTION AddOne(x Score) RETURNS Score AS (x + 1) SELECT AddOne(5)",
        "SELECT lambda, p.lambda FROM RidgeParams AS p",
    ],
)
def test_hol_productions_lossless_roundtrip_lark_and_sqlglot(sql_query: str):
    assert parse_sql(sql_query) is not None, f"Lark failed to parse: {sql_query}"
    ast1 = sqlglot.parse_one(sql_query, read=UrsinaSQL)
    roundtrip_sql = ast1.sql(dialect=UrsinaSQL)
    assert parse_sql(roundtrip_sql) is not None, f"Lark failed on roundtripped SQL: {roundtrip_sql}"
    ast2 = sqlglot.parse_one(roundtrip_sql, read=UrsinaSQL)
    assert ast1 == ast2, f"SQLGlot bijection failed:\n  Orig: {sql_query}\n  Round: {roundtrip_sql}"


@pytest.mark.parametrize(
    "legacy_rejected_sql",
    [
        "DECLARE TYPE Score AS NUMERIC; SELECT 1",
        "DECLARE FUNCTION AddOne(x INT) RETURNS INT AS (x + 1); SELECT AddOne(1)",
        "CREATE FUNCTION AddOne(x INT) RETURNS INT AS (x + 1); SELECT AddOne(1)",
        "CREATE TYPE Score AS NUMERIC; SELECT 1",
    ],
)
def test_strict_define_only_rejects_declare_and_create_hol(legacy_rejected_sql: str):
    with pytest.raises(Exception):
        parse_sql(legacy_rejected_sql)


# ---------------------------------------------------------------------------
# 2. HOL-01: Cyclic & Duplicate DEFINE TYPE Aliases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DEFINE TYPE A AS A; SELECT 1",
        "DEFINE TYPE A AS B; DEFINE TYPE B AS A; SELECT 1",
        "DEFINE TYPE F AS FUNCTION(F) RETURNS NUMERIC; SELECT 1",
        "DEFINE TYPE Score AS NUMERIC; DEFINE TYPE Score AS INT; SELECT 1",
    ],
)
def test_hol01_rejects_cyclic_and_duplicate_type_aliases(bad_sql: str):
    with pytest.raises(UrsinasCompilerError) as exc_info:
        _validate(bad_sql)
    assert "HOL-01" in str(exc_info.value)


def test_hol01_accepts_acyclic_type_alias_chain():
    info = _validate(
        "DEFINE TYPE T; "
        "DEFINE TYPE BaseScore AS NUMERIC; "
        "DEFINE TYPE Mapper AS FUNCTION(BaseScore) RETURNS PREDICATE(BaseScore); "
        "SELECT 1"
    )
    env: HolTypeEnv = info["hol_type_env"]
    assert "T" in env.type_vars
    resolved = env.resolve(BaseHolType("mapper"))
    assert isinstance(resolved, ArrowType)
    assert resolved.kind == "FUNCTION"
    assert resolved.param_types == (BaseHolType("NUMERIC"),)
    assert isinstance(resolved.return_type, ArrowType)
    assert resolved.return_type.kind == "PREDICATE"


# ---------------------------------------------------------------------------
# 3. HOL-02: Bounded Recursive DEFINE FUNCTION
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DEFINE FUNCTION Fact(n INT) RETURNS INT AS (CASE WHEN n <= 1 THEN 1 ELSE n * Fact(n - 1) END); SELECT Fact(5)",
        (
            "DEFINE FUNCTION EvenF(n INT) RETURNS BOOL AS (CASE WHEN n = 0 THEN TRUE ELSE OddF(n - 1) END); "
            "DEFINE FUNCTION OddF(n INT) RETURNS BOOL AS (CASE WHEN n = 0 THEN FALSE ELSE EvenF(n - 1) END); "
            "SELECT EvenF(4)"
        ),
        "DEFINE FUNCTION Fact(n INT) RETURNS INT AS (CASE WHEN n <= 1 THEN 1 ELSE n * Fact(n - 1) END) MAX_DEPTH 0; SELECT Fact(5)",
        "DEFINE FUNCTION Fact(n INT) RETURNS INT AS (CASE WHEN n <= 1 THEN 1 ELSE n * Fact(n - 1) END) MAX_DEPTH 300; SELECT Fact(5)",
    ],
)
def test_hol02_rejects_unbounded_or_invalid_max_depth_recursive_function(bad_sql: str):
    with pytest.raises(UrsinasCompilerError) as exc_info:
        _validate(bad_sql)
    assert "HOL-02" in str(exc_info.value)


def test_hol02_allows_bounded_recursive_define_function():
    info = _validate(
        "DEFINE FUNCTION Fact(n INT) RETURNS INT AS (CASE WHEN n <= 1 THEN 1 ELSE n * Fact(n - 1) END) MAX_DEPTH 10; "
        "SELECT Fact(5)"
    )
    assert info["symbols"]["fact"][2] == 10


# ---------------------------------------------------------------------------
# 4. HOL-03: Anti-Y-Combinator / Self-Application Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT (LAMBDA (f) -> f(f))(LAMBDA (x) -> x)",
        "DEFINE FUNCTION BadY(f FUNCTION(NUMERIC) RETURNS NUMERIC) RETURNS NUMERIC AS (f(f)); SELECT 1",
        "DEFINE FUNCTION MakeOmega() RETURNS FUNCTION(NUMERIC) RETURNS NUMERIC AS (LAMBDA (g) -> g(g)); SELECT 1",
    ],
)
def test_hol03_rejects_self_application_anti_y_combinator(bad_sql: str):
    with pytest.raises(UrsinasCompilerError) as exc_info:
        _validate(bad_sql)
    assert "HOL-03" in str(exc_info.value)


def test_hol03_allows_nested_non_self_application():
    info = _validate(
        "DEFINE FUNCTION ApplyTwice(f FUNCTION(NUMERIC) RETURNS NUMERIC, x NUMERIC) RETURNS NUMERIC AS (f(f(x))); "
        "SELECT ApplyTwice(LAMBDA (v NUMERIC) -> v + 1.0, 5.0)"
    )
    assert "applytwice" in info["hol_type_env"].callables


# ---------------------------------------------------------------------------
# 5. HOL-04: No Escaping Unapplied Callables in SELECT Projections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT LAMBDA (x) -> x + 1",
        (
            "DEFINE FUNCTION MakeAdder(bias NUMERIC) RETURNS FUNCTION(NUMERIC) RETURNS NUMERIC "
            "AS (LAMBDA (x NUMERIC) -> x + bias); "
            "SELECT MakeAdder(10.0)"
        ),
        "DEFINE PREDICATE IsHigh(x NUMERIC) AS (x > 50000); SELECT IsHigh FROM Employees",
        "LET inc = LAMBDA (x NUMERIC) -> x + 1; SELECT inc FROM Employees",
        "SELECT (LAMBDA (x) -> LAMBDA (y) -> x + y)(3)",
    ],
)
def test_hol04_rejects_unapplied_callables_escaping_select(bad_sql: str):
    with pytest.raises(UrsinasCompilerError) as exc_info:
        _validate(bad_sql)
    assert "HOL-04" in str(exc_info.value)


def test_hol04_allows_fully_applied_curried_and_ho_calls():
    info = _validate(
        "DEFINE FUNCTION MakeAdder(bias NUMERIC) RETURNS FUNCTION(NUMERIC) RETURNS NUMERIC "
        "AS (LAMBDA (x NUMERIC) -> x + bias); "
        "DEFINE PREDICATE ApplyPred<T>(p PREDICATE(T), x T) AS (p(x)); "
        "SELECT MakeAdder(10.0)(5.0), (LAMBDA (x, y) -> x + y)(3, 4), "
        "ApplyPred(LAMBDA (v) -> v > 50000, salary), lambda FROM RidgeParams"
    )
    assert isinstance(info["hol_type_env"].callables["makeadder"].return_type, ArrowType)


# ---------------------------------------------------------------------------
# 6. HOL-05: GUARD-03 Crisp / Fuzzy Boundary Across HOL Arrow Types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DEFINE FUNCTION BadCrisp(x NUMERIC) RETURNS BOOL AS (x IS high); SELECT BadCrisp(5.0)",
        (
            "DEFINE PREDICATE ApplyPred(p PREDICATE(NUMERIC), x NUMERIC) AS (p(x)); "
            "SELECT * FROM Employees WHERE ApplyPred(LAMBDA (v) -> v IS high, salary)"
        ),
        (
            "DEFINE PREDICATE Near50k(v NUMERIC) AS (v IS high); "
            "DEFINE FUNCTION CheckBool(f FUNCTION(NUMERIC) RETURNS BOOL, x NUMERIC) RETURNS BOOL AS (f(x)); "
            "SELECT CheckBool(Near50k, salary) FROM Employees"
        ),
    ],
)
def test_hol05_rejects_fuzzy_callable_decay_into_crisp_bool_boundary(bad_sql: str):
    with pytest.raises(UrsinasCompilerError) as exc_info:
        _validate(bad_sql)
    assert "HOL-05" in str(exc_info.value)


@pytest.mark.parametrize(
    "ok_sql",
    [
        (
            "DEFINE PREDICATE ApplyPred(p PREDICATE(NUMERIC), x NUMERIC) AS (p(x)); "
            "SELECT * FROM Employees SOFT WHERE ApplyPred(LAMBDA (v) -> v IS high, salary)"
        ),
        (
            "DEFINE PREDICATE ApplyPred(p PREDICATE(NUMERIC), x NUMERIC) AS (p(x)); "
            "SELECT * FROM Employees WHERE CAST(ApplyPred(LAMBDA (v) -> v IS high, salary) AS BOOL AT 0.5)"
        ),
        (
            "DEFINE PREDICATE ApplyPred(p PREDICATE(NUMERIC), x NUMERIC) AS (p(x)); "
            "SELECT * FROM Employees WHERE ApplyPred(LAMBDA (v) -> v > 50000, salary)"
        ),
    ],
)
def test_hol05_allows_soft_where_explicit_alpha_cut_and_crisp_ho(ok_sql: str):
    _validate(ok_sql)


# ---------------------------------------------------------------------------
# 7. HOL-06: Callable Arity & Finite HO Quantifier Family Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT (LAMBDA (x, y) -> x + y)(3)",
        "DEFINE FUNCTION Add2(a NUMERIC, b NUMERIC) RETURNS NUMERIC AS (a + b); SELECT Add2(1)",
        (
            "DEFINE PREDICATE ApplyPred(p PREDICATE(NUMERIC), x NUMERIC) AS (p(x)); "
            "SELECT ApplyPred(42, salary) FROM Employees"
        ),
        (
            "DEFINE PREDICATE ApplyPred(p PREDICATE(NUMERIC), x NUMERIC) AS (p(x)); "
            "SELECT ApplyPred(LAMBDA (a, b) -> a = b, salary) FROM Employees"
        ),
        "SELECT * FROM Employees WHERE FOR ALL P IN (UnknownPred) : (P(emp_id))",
        "LET scalar = 5; SELECT * FROM Employees WHERE FOR ALL P IN (scalar) : (P(emp_id))",
        (
            "DEFINE PREDICATE IsSenior(id INT) AS (id > 0); "
            "SELECT * FROM Pairs WHERE FOR ALL (RELATION R IN (IsSenior) : R(a, b))"
        ),
        (
            "DEFINE PREDICATE SamePair(a INT, b INT) AS (a = b); "
            "SELECT * FROM Employees WHERE FOR ALL P IN (SamePair) : (P(emp_id))"
        ),
    ],
)
def test_hol06_rejects_arity_kind_and_unknown_family_errors(bad_sql: str):
    with pytest.raises(UrsinasCompilerError) as exc_info:
        _validate(bad_sql)
    assert "HOL-06" in str(exc_info.value)


def test_hol06_accepts_valid_finite_families():
    _validate(
        "DEFINE PREDICATE IsSenior(id INT) AS (id > 10); "
        "DEFINE PREDICATE IsActive(id INT) AS (id < 1000); "
        "SELECT * FROM Employees WHERE FOR ALL (PREDICATE P IN (IsSenior, IsActive, LAMBDA (v) -> v != 99) : P(emp_id))"
    )


# ---------------------------------------------------------------------------
# 8. Unit Tests: CallableRegistry & parse_ast_hol_type
# ---------------------------------------------------------------------------


def test_callable_registry_from_ast_registers_hol_define_function():
    sql = (
        "DEFINE FUNCTION MakeScaled<T>(w T, bias NUMERIC) RETURNS FUNCTION(NUMERIC) RETURNS NUMERIC "
        "AS (LAMBDA (x NUMERIC) -> p.scale * x + bias); "
        "SELECT MakeScaled(1.0, 2.0)(3.0)"
    )
    ast = sqlglot.parse_one(sql, read=UrsinaSQL)
    reg = CallableRegistry.from_ast(ast)
    spec = reg.get("makescaled")
    assert spec is not None
    assert spec.kind == "FUNCTION"
    assert spec.type_params == ("T",)
    assert spec.return_type == TruthType.CALLABLE
    assert spec.is_learnable is True

    info = validate_fol_guards(ast, query_str=sql)
    arrow = info["hol_type_env"].callables["makescaled"]
    assert arrow.param_types[0] == TypeVar("T")
    assert arrow.param_types[1] == BaseHolType("NUMERIC")
    assert isinstance(arrow.return_type, ArrowType)

    # Direct parse_ast_hol_type smoke check
    assert parse_ast_hol_type(None) == BaseHolType("ANY")
    assert parse_ast_hol_type("T", type_vars=("T",)) == TypeVar("T")
