# Contributing to UrsinaSQL

Thank you for your interest in contributing to UrsinaSQL! Before opening a pull
request or distributing modified builds, please review the licensing terms and
architectural invariants below.

## Licensing & AI Contribution Policy

All contributions are governed by [LICENSE.md](LICENSE.md):

1. **Human-in-the-Loop AI Modification Warranty (Clause 5):**
   Every patch, bug fix, or derived work MUST be written or explicitly reviewed,
   understood, and validated by a human contributor who assumes full legal
   authorship and liability. Unchecked autonomous or unreviewed AI-generated code
   submissions are strictly prohibited.
2. **Commercial Revenue Limit (Clause 4):**
   Commercial use by entities generating gross annual revenue exceeding
   `$1,000,000 USD` requires a separate commercial license.

## Architectural Invariants

1. **3-Plane Micro-Kernel Decoupling (`ursinas_core`):**
   `ursinas_core` is the zero-PyTorch Control Plane. Never import `torch` inside
   `ursinas_core`.
2. **Zero-Conflict Reversible Grammar (`ursina_sql/ursinasql.lark`):**
   Keep the LALR(1) grammar free of shift/reduce conflicts and compatible with
   MCTS reversible grammar rules (`tests/test_mcts_reversible_grammar.py`).
3. **Pure OLAP & Asymmetric Truth Lattice:**
   Preserve declarative `DEFINE`-only semantics (`DEFINE DOMAIN`, `DEFINE SCHEMA ON`,
   `DEFINE PREDICATE`, `DEFINE RELATION`, `DEFINE TYPE`, `DEFINE FUNCTION`) and
   explicit `CAST(f AS BOOL AT tau)` truth narrowing (`GUARD-03`).

## Local Verification Before Opening a PR

Run the public grammar, FOL, HOL, and autograd/discrete safety suites:

```bash
pytest tests/ -v
```
