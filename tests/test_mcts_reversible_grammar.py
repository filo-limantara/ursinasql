from pathlib import Path
import pytest
import sqlglot
from lark import Lark

from ursina_sql.language import parse_sql
from ursina_sql.ursinasqlv2 import UrsinaSQL
from validate_mcts_grammar import MCTSGrammarValidator, ReversibleASTBuilder, run_self_tests


REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT_LARK = REPO_ROOT / "ursinasql.lark"
PKG_LARK = REPO_ROOT / "ursina_sql" / "ursinasql.lark"


def test_mcts_validator_builtin_self_tests():
    """Verify validate_mcts_grammar self-tests pass against the specification rules."""
    assert run_self_tests(verbose=False) is True


@pytest.mark.parametrize("strict_schema_slots", [False, True])
@pytest.mark.parametrize("lark_path", [ROOT_LARK, PKG_LARK], ids=["root_lark", "pkg_lark"])
def test_ursinasql_lark_passes_mcts_and_reversible_spec(lark_path: Path, strict_schema_slots: bool):
    """Ensure ursinasql.lark passes all 8 MCTS & Reversible Grammar spec checks with 0 errors/warnings."""
    assert lark_path.is_file(), f"Missing grammar file: {lark_path}"
    assert ROOT_LARK.read_text(encoding="utf-8") == PKG_LARK.read_text(encoding="utf-8"), (
        "Root ursinasql.lark and ursina_sql/ursinasql.lark must remain identical."
    )

    validator = MCTSGrammarValidator(
        strict_schema_slots=strict_schema_slots,
        max_branching_factor=12,
        start_symbol="start",
    )
    report = validator.validate_file(lark_path)

    assert report.passed, report.format_text()
    assert report.lark_runtime_used is True
    assert len(report.errors) == 0, report.format_text()
    assert len(report.warnings) == 0, report.format_text()
    assert all(report.checks_summary.values()), report.checks_summary
    assert report.metrics["max_rule_branching_factor"] <= 12
    assert report.metrics["reversibility_roundtrip_tests"] >= 5
    assert report.metrics["reversibility_roundtrip_passed"] == report.metrics["reversibility_roundtrip_tests"]


def test_mcts_interactive_accepts_token_masking():
    """Verify Lark LALR(1) interactive accepts() cleanly exposes valid soft/hard transitions for MCTS."""
    grammar_text = ROOT_LARK.read_text(encoding="utf-8")
    parser = Lark(grammar_text, start="start", parser="lalr")

    # After FROM table alias, MCTS must see all valid joins and NOT bare KW_OUTER
    ip_join = parser.parse_interactive("SELECT * FROM a ")
    ip_join.exhaust_lexer()
    accepts_join = ip_join.accepts()
    for tok in (
        "KW_JOIN",
        "KW_LEFT",
        "KW_RIGHT",
        "KW_INNER",
        "KW_FULL",
        "KW_CROSS",
        "KW_DOT",
        "KW_SOFT_JOIN",
        "KW_SOFTMAX_JOIN",
        "KW_QUADRATIC_ATTENTION_JOIN",
        "KW_ELASTIC_OP",
        "KW_ANTI_OUTER_JOIN",
        "KW_EXCLUSIVE_JOIN",
        "KW_WHERE",
        "KW_SOFT_WHERE",
    ):
        assert tok in accepts_join, f"Missing expected MCTS token {tok} in {sorted(accepts_join)}"
    assert "KW_OUTER" not in accepts_join

    # In projection list, MCTS must see soft branching tokens
    ip_proj = parser.parse_interactive("SELECT ")
    ip_proj.exhaust_lexer()
    accepts_proj = ip_proj.accepts()
    for tok in ("KW_SOFT_IF", "KW_SOFT_CASE", "KW_SOFTMAX_CASE", "KW_ELASTIC_OP"):
        assert tok in accepts_proj, f"Missing expected projection token {tok} in {sorted(accepts_proj)}"


def test_query_ast_query_lossless_roundtrip_comprehensive():
    """Verify full Query -> AST -> Query lossless bijection across Lark and UrsinaSQL AST."""
    parser = Lark(ROOT_LARK.read_text(encoding="utf-8"), start="start", parser="lalr")
    builder = ReversibleASTBuilder()

    # 1. Specification ReversibleASTBuilder canonical & formatting-invariance roundtrips
    canon_queries = [
        "SELECT id, name FROM users",
        "SELECT u.id, u.salary + 1000 FROM users AS u WHERE u.age >= 21 AND u.active = 1 LIMIT 50",
        "SELECT a + b - c FROM metrics WHERE x = 1 OR y = 2 AND z = 3",
        "SELECT COALESCE(u.nickname, 'anonymous'), COUNT(u.id) FROM users AS u LIMIT 10",
        "SELECT src FROM src ORDER BY src DESC OFFSET 1",
        "SELECT u.id, u.name FROM users AS u ORDER BY u.id DESC LIMIT 10 OFFSET 2",
    ]
    for q in canon_queries:
        ast1 = builder.transform(parser.parse(q))
        sql_out = ast1.to_sql()
        ast2 = builder.transform(parser.parse(sql_out))
        assert ast1 == ast2, f"ReversibleASTBuilder mismatch for {q!r} -> {sql_out!r}"

    ast_a = builder.transform(parser.parse("SELECT u.id, u.name FROM users AS u WHERE u.age >= 21 LIMIT 10"))
    ast_b = builder.transform(parser.parse("select   u.id ,  u.name\n  from   users   as   u\n  where  u.age >= 21   limit 10"))
    assert ast_a == ast_b and ast_a.to_sql() == ast_b.to_sql()

    # 2. Full UrsinaSQL dialect lossless roundtrip + Lark validation across all soft/hard/dot-join constructs
    ursina_queries = [
        "SELECT * FROM tbl1 a JOIN tbl2 b ON a.id = b.id",
        "SELECT * FROM tbl1 a FULL OUTER JOIN tbl2 b ON a.id = b.id",
        "SELECT * FROM tbl1 a ANTI OUTER JOIN tbl2 b ON a.id = b.id",
        "SELECT * FROM tbl1 a EXCLUSIVE JOIN tbl2 b ON a.id = b.id",
        "SELECT * FROM tbl1 a SOFT JOIN tbl2 b ON a.emb = b.emb",
        "SELECT * FROM tbl1 a SOFTMAX JOIN tbl2 b ON similarity(a.emb, b.emb)",
        "SELECT * FROM tbl1 a QUADRATIC ATTENTION JOIN tbl2 b ON similarity(a.emb, b.emb)",
        "SELECT * FROM tbl1 a QUADRATIC ATTENTION JOIN tbl2 b ON similarity(a.emb, b.emb) AS s1",
        "SELECT * FROM tbl1 a ELASTIC(p.c) JOIN tbl2 b ON cosine_similarity(a.emb, b.emb)",
        "SELECT * FROM tbl1 a ELASTIC(1.34) JOIN tbl2 b ON [a.e0, a.e1] = [b.e0, b.e1]",
        "SELECT * FROM tbl1 a DOT JOIN tbl2 b ON (a.e0, a.e1) MATCH (b.e0, b.e1) USING (i * j) AS s",
        "SELECT * FROM tbl1 a DOT JOIN tbl2 b ON (a.e0, a.e1) MATCH (b.e0, b.e1) USING ((i - j) ** 2) AS s",
        "SELECT * FROM tbl1 a DOT JOIN tbl2 b ON (a.e0, a.e1) MATCH (b.e0, b.e1) USING (abs(i - j)) AS s",
        "SELECT src FROM src ORDER BY src DESC OFFSET 1",
        "SELECT u.id, u.name FROM users AS u ORDER BY u.id DESC LIMIT 10 OFFSET 2",
        "SELECT a.x, soft_weight FROM tbl1 a SOFT WHERE a.x > 0.5 AND a.y < 1.0 GROUP BY a.grp",
        "SELECT SOFT IF a.x > 0.5 THEN 1.0 ELSE 0.0 END AS s FROM tbl1 a",
        "SELECT SOFT CASE WHEN a.x > 0.5 THEN 1.0 WHEN a.x < -0.5 THEN -1.0 ELSE 0.0 END AS sc FROM tbl1 a",
        "SELECT SOFTMAX CASE WHEN a.x > 0.5 THEN 1.0 ELSE 0.0 END AS sm FROM tbl1 a",
        "SELECT ELASTIC(p.c) CASE WHEN a.x > 0.5 THEN p.v1 ELSE p.v2 END AS ec FROM tbl1 a",
        "SELECT (CASE WHEN a.x > 0.5 THEN 1.0 ELSE -1.0 END) AS hard_t, entmax15(a.x) AS e15, entmax_elastic(a.x, p.c) AS ee FROM tbl1 a",
        (
            "config { model_mode = 'train', optimizer = 'adam', lr = 0.03, epochs = 20, loss_id = 'loss_calc' } "
            "with parameters p as (Optimized Tensor(3, 4, init='xavier') w_emb), "
            "h as (select matmul([a.x_age, a.x_rev, a.c_tier], p.w_emb) as emb from customers a soft where a.x_rev > 1000.0) "
            "select * from h"
        ),
        (
            "WITH PARAMETERS p AS (Optimized Tensor(1) sp_sigma = sp_sigma_init, Optimized Tensor(1) sp_short_c = sp_short_c_init), "
            "FUZZY SETS (short AS GAUSSMF(sigma=p.sp_sigma, c=p.sp_short_c), long AS GAUSSMF(sigma=p.sp_sigma, c=3.8067)), "
            "msg AS (SELECT softmax([a.x IS short, a.x IS long]) AS f FROM tbl1 a) "
            "SELECT * FROM msg"
        ),
    ]
    for q in ursina_queries:
        assert parse_sql(q) is not None, f"Lark parse failed: {q}"
        ast1 = sqlglot.parse_one(q, read=UrsinaSQL)
        roundtrip_sql = ast1.sql(dialect=UrsinaSQL)
        assert parse_sql(roundtrip_sql) is not None, f"Lark failed on roundtripped SQL: {roundtrip_sql}"
        ast2 = sqlglot.parse_one(roundtrip_sql, read=UrsinaSQL)
        assert ast1 == ast2, f"Lossless AST bijection failed:\n  Orig: {q}\n  Round: {roundtrip_sql}"

    # 3. Syntactic sugar forms (e.g. C-style ternary `? :`) parse in Lark and reach canonical AST bijection
    sugar_q = "SELECT (a.x > 0.5 ? 1.0 : -1.0) AS hard_t FROM tbl1 a"
    assert parse_sql(sugar_q) is not None
    canon_sql = sqlglot.parse_one(sugar_q, read=UrsinaSQL).sql(dialect=UrsinaSQL)
    assert parse_sql(canon_sql) is not None
    canon_ast1 = sqlglot.parse_one(canon_sql, read=UrsinaSQL)
    canon_ast2 = sqlglot.parse_one(canon_ast1.sql(dialect=UrsinaSQL), read=UrsinaSQL)
    assert canon_ast1 == canon_ast2
