# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report security issues **privately** via GitHub Security Advisories on
the repository (or direct private contact with the maintainer) before opening a
public issue. Do not post proof-of-concept exploits targeting multi-tenant hosts
in public discussions.

## Execution & Threat Model (`SEC-2` vs. Multi-Tenant Servers)

UrsinaSQL is designed for **single-tenant local and notebook (e.g., Google
Colab) workflows** where the caller owns the Python runtime:

1. **Dynamic Compilation via `exec()`:**
   - The query executor (`ursina_sql/executor.py`) compiles lowered relational scripts
     via Python bytecode `exec()`.
   - The SSA PyTorch module compiler (`ursina_torch/ssa/compiler.py`) instantiates
     compiled `nn.Module` / Estimator subclasses via `exec()`.
2. **`SEC-2` AST Guardrails:**
   - Generated query scripts pass through AST node-whitelist (`_ALLOWED_AST_NODES`)
     and blacklisted-call validation (`_validate_generated_code`), plus strict
     user-body validation (`_validate_body_lines`, disallowing imports, class/function
     definitions, and dunder attributes).
   - **Important:** CPython AST checks and blacklists are **not** a kernel security
     boundary against malicious untrusted SQL (string-based gadget lookups or memory/CPU
     exhaustion remain possible inside Python).
3. **Mandatory Multi-Tenant Server Hardening:**
   - Never expose raw UrsinaSQL query execution to untrusted internet users directly
     inside a privileged host process.
   - Any multi-tenant service must add OS/container defense-in-depth: ephemeral
     worker subprocesses with `RLIMIT_AS`/`RLIMIT_CPU` limits and hard wall-clock
     timeouts (`<= 10s`), AST validation across `ursina_torch/ssa/compiler.py`,
     non-root read-only container filesystem, zero-IAM service account, blocked
     outbound internet egress, and per-IP rate limiting.

## Supply-Chain Verification

Always verify release wheel integrity against the published `SHA256SUMS.txt`
ledger before installing:

```bash
sha256sum -c SHA256SUMS.txt
```
