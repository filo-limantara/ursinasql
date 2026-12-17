"""Pure-stdlib documentation example registry and AST snippet extractor (SSOT).

Zero heavy runtime imports (no torch, pandas, or compiler modules) so both
documentation build scripts and pytest integrity guards execute in milliseconds.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import textwrap
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


VALID_LAYERS: Tuple[str, ...] = ("layer1_core", "layer2_fol", "layer3_hol")
_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_START_MARKER_RE = re.compile(r"^\s*#\s*--8<--\s*\[start:(code|sql)\]\s*$")
_END_MARKER_RE = re.compile(r"^\s*#\s*--8<--\s*\[end:(code|sql)\]\s*$")
_SQL_START_RE = re.compile(r"^\s*(?:CONFIG|WITH|DEFINE|LET|SELECT|FOR|THERE)\b", re.IGNORECASE)


@dataclass(frozen=True)
class DocExampleSpec:
    """Metadata and extracted code/SQL slices for a pytest-verified doc example."""

    id: str
    layer: str
    section: str
    title: str
    order: int = 100
    grammar_rules: Tuple[str, ...] = ()
    symbols: Tuple[str, ...] = ()
    summary: str = ""
    file: str = ""
    test_name: str = ""
    start_line: int = 0
    end_line: int = 0
    code: str = ""
    sql: str = ""


def doc_example(
    *,
    id: str,
    layer: str,
    section: str,
    title: str,
    order: int = 100,
    grammar_rules: Sequence[str] = (),
    symbols: Sequence[str] = (),
    summary: str = "",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Attach documentation metadata to a pytest test function with zero runtime overhead."""
    if not isinstance(id, str) or not _ID_PATTERN.match(id):
        raise ValueError(
            f"Invalid @doc_example id {id!r}: must match ^[a-z0-9][a-z0-9_.-]*$"
        )
    if layer not in VALID_LAYERS:
        raise ValueError(
            f"Invalid @doc_example layer {layer!r} for {id!r}: expected one of {VALID_LAYERS}"
        )
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"Invalid @doc_example title for {id!r}: must be non-empty")

    meta = {
        "id": id,
        "layer": layer,
        "section": section.strip(),
        "title": title.strip(),
        "order": int(order),
        "grammar_rules": tuple(str(r) for r in grammar_rules),
        "symbols": tuple(str(s) for s in symbols),
        "summary": str(summary).strip(),
    }

    def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        setattr(func, "_doc_example_meta", meta)
        return func

    return _decorator


def _clean_block(raw_lines: Sequence[str]) -> str:
    """Dedent extracted lines and strip outer blank lines."""
    dedented = textwrap.dedent("\n".join(raw_lines))
    lines = dedented.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _strip_all_markers(raw_lines: Sequence[str]) -> List[str]:
    """Remove any snippet marker comments when building fallback code blocks."""
    return [
        ln
        for ln in raw_lines
        if not _START_MARKER_RE.match(ln) and not _END_MARKER_RE.match(ln)
    ]


def _unwrap_sql_assignment(raw_text: str) -> str:
    """Unwrap a single `sql = \"\"\"...\"\"\"` or f-string assignment into pure SQL."""
    stripped = raw_text.strip()
    if not stripped:
        return ""
    try:
        tree = ast.parse(stripped)
    except SyntaxError:
        return stripped
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assign):
        val = tree.body[0].value
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            return textwrap.dedent(val.value).strip()
        if isinstance(val, ast.JoinedStr):
            seg = ast.get_source_segment(stripped, val)
            if seg:
                for q in ('f"""', "f'''", 'F"""', "F'''", '"""', "'''", 'f"', "f'", '"', "'"):
                    tail = q[-3:] if len(q) >= 3 else q[-1:]
                    if seg.startswith(q) and seg.endswith(tail) and len(seg) > len(q) + len(tail):
                        return textwrap.dedent(seg[len(q) : -len(tail)]).strip()
    return stripped


def _extract_sql_from_python(code: str) -> str:
    """Inspect Python snippet AST to extract the primary SQL query literal if present."""
    if not code.strip():
        return ""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""

    candidates: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            target_names = [
                t.id.lower()
                for t in node.targets
                if isinstance(t, ast.Name)
            ]
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                text = node.value.value.strip()
                if any(
                    name in ("sql", "query") or name.startswith("sql_") or name.endswith("_sql")
                    for name in target_names
                ) and _SQL_START_RE.match(text):
                    candidates.append((getattr(node, "lineno", 0), text))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    text = node.args[0].value.strip()
                    if _SQL_START_RE.match(text):
                        candidates.append((getattr(node, "lineno", 0), text))

    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0])
    return textwrap.dedent(candidates[0][1]).strip()


def _fallback_body_slice(
    lines: Sequence[str],
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Tuple[str, int, int]:
    """Extract dedented function body skipping def header and optional docstring."""
    if not func_node.body:
        return "", func_node.lineno, func_node.lineno

    body_nodes = list(func_node.body)
    first = body_nodes[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        body_nodes = body_nodes[1:]

    if not body_nodes:
        return "", func_node.lineno, func_node.lineno

    start_ln = body_nodes[0].lineno
    end_ln = getattr(body_nodes[-1], "end_lineno", body_nodes[-1].lineno) or body_nodes[-1].lineno
    raw_slice = _strip_all_markers(lines[start_ln - 1 : end_ln])
    return _clean_block(raw_slice), start_ln, end_ln


def extract_snippet_slices(
    lines: Sequence[str],
    func_start: int,
    func_end: int,
    func_node: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None,
) -> Tuple[str, str, int, int]:
    """Extract labeled `# --8<-- [start:code/sql]` slices from lines func_start..func_end (1-based).

    Supports independent or nested `[start:sql]` inside `[start:code]`; marker lines
    themselves are omitted from all extracted buffers.
    """
    collected: Dict[str, List[str]] = {"code": [], "sql": []}
    ranges: Dict[str, List[Tuple[int, int]]] = {"code": [], "sql": []}
    active: Dict[str, Tuple[int, List[str]]] = {}

    for lineno in range(func_start, min(func_end, len(lines)) + 1):
        line = lines[lineno - 1]
        m_start = _START_MARKER_RE.match(line)
        if m_start:
            kind = m_start.group(1)
            if kind in active:
                raise ValueError(
                    f"Duplicate snippet start marker [{kind}] at line {lineno} while already open"
                )
            active[kind] = (lineno + 1, [])
            continue

        m_end = _END_MARKER_RE.match(line)
        if m_end:
            kind = m_end.group(1)
            if kind not in active:
                raise ValueError(f"Unexpected snippet end marker [end:{kind}] at line {lineno}")
            start_ln, buf = active.pop(kind)
            cleaned = _clean_block(buf)
            if not cleaned:
                raise ValueError(f"Empty explicit [{kind}] snippet slice ending at line {lineno}")
            if kind == "sql":
                cleaned = _unwrap_sql_assignment(cleaned)
            collected[kind].append(cleaned)
            ranges[kind].append((start_ln, max(start_ln, lineno - 1)))
            continue

        for _, (_, buf) in active.items():
            buf.append(line)

    if active:
        open_kind, (start_ln, _) = next(iter(active.items()))
        raise ValueError(
            f"Unclosed snippet start marker [start:{open_kind}] opened at line {start_ln - 1}"
        )

    if collected["code"]:
        code_text = "\n\n".join(collected["code"])
        slice_start = ranges["code"][0][0]
        slice_end = ranges["code"][-1][1]
    elif func_node is not None:
        code_text, slice_start, slice_end = _fallback_body_slice(lines, func_node)
    else:
        body_slice = _strip_all_markers(lines[func_start:func_end])
        code_text = _clean_block(body_slice)
        slice_start = min(func_start + 1, func_end)
        slice_end = func_end

    if collected["sql"]:
        sql_text = "\n\n".join(collected["sql"])
    else:
        sql_text = _extract_sql_from_python(code_text)

    if not code_text and not sql_text:
        raise ValueError(f"Empty @doc_example snippet body between lines {func_start}..{func_end}")

    return code_text, sql_text, slice_start, slice_end


def _find_doc_example_decorator(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Optional[ast.Call]:
    """Return the @doc_example(...) Call node on a function definition, if present."""
    for dec in func_node.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        target = dec.func
        if isinstance(target, ast.Name) and target.id == "doc_example":
            return dec
        if isinstance(target, ast.Attribute) and target.attr == "doc_example":
            return dec
    return None


def _parse_decorator_kwargs(call_node: ast.Call, rel_path: str, func_name: str) -> Dict[str, Any]:
    """Strictly literal-eval keyword arguments of @doc_example(...)."""
    if call_node.args:
        raise ValueError(
            f"@doc_example on {rel_path}::{func_name} must use keyword arguments only"
        )
    kwargs: Dict[str, Any] = {}
    for kw in call_node.keywords:
        if kw.arg is None:
            raise ValueError(f"@doc_example on {rel_path}::{func_name} cannot use **kwargs unpacking")
        try:
            kwargs[kw.arg] = ast.literal_eval(kw.value)
        except Exception as exc:
            raise ValueError(
                f"Non-literal @doc_example argument {kw.arg!r} in {rel_path}::{func_name}: {exc}"
            ) from exc

    for required in ("id", "layer", "section", "title"):
        if required not in kwargs:
            raise ValueError(
                f"@doc_example on {rel_path}::{func_name} missing required argument {required!r}"
            )
    if not isinstance(kwargs["id"], str) or not _ID_PATTERN.match(kwargs["id"]):
        raise ValueError(
            f"Invalid @doc_example id {kwargs['id']!r} in {rel_path}::{func_name}"
        )
    if kwargs["layer"] not in VALID_LAYERS:
        raise ValueError(
            f"Invalid @doc_example layer {kwargs['layer']!r} in {rel_path}::{func_name}"
        )
    if not isinstance(kwargs["title"], str) or not kwargs["title"].strip():
        raise ValueError(
            f"Empty @doc_example title in {rel_path}::{func_name}"
        )
    return kwargs


def collect_doc_examples(
    tests_root: Path,
    project_root: Optional[Path] = None,
) -> List[DocExampleSpec]:
    """AST-scan tests_root and extract all @doc_example specs deterministically."""
    tests_root = Path(tests_root).resolve()
    base_root = Path(project_root).resolve() if project_root is not None else tests_root.parent
    specs: List[DocExampleSpec] = []
    seen_ids: Dict[str, str] = {}

    if not tests_root.exists():
        return specs

    for py_file in sorted(tests_root.rglob("*.py")):
        if any(part in ("__pycache__", ".pytest_cache") for part in py_file.parts):
            continue
        try:
            content = py_file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = py_file.read_text(encoding="utf-16", errors="ignore")

        try:
            tree = ast.parse(content, filename=str(py_file))
        except SyntaxError:
            continue

        rel_path = py_file.relative_to(base_root).as_posix()
        lines = content.splitlines()

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            dec_call = _find_doc_example_decorator(node)
            if dec_call is None:
                continue

            kwargs = _parse_decorator_kwargs(dec_call, rel_path, node.name)
            ex_id = kwargs["id"]
            if ex_id in seen_ids:
                raise ValueError(
                    f"Duplicate @doc_example id {ex_id!r} in {rel_path}::{node.name} "
                    f"(already defined in {seen_ids[ex_id]})"
                )
            seen_ids[ex_id] = f"{rel_path}::{node.name}"

            func_end = getattr(node, "end_lineno", node.lineno) or node.lineno
            def_line = lines[node.lineno - 1]
            def_indent = len(def_line) - len(def_line.lstrip(" "))
            scan_end = func_end
            while scan_end < len(lines):
                nxt = lines[scan_end]
                if nxt.strip() and (len(nxt) - len(nxt.lstrip(" "))) <= def_indent:
                    break
                scan_end += 1

            code_text, sql_text, slice_start, slice_end = extract_snippet_slices(
                lines, node.lineno, scan_end, func_node=node
            )

            grammar_rules = tuple(str(r) for r in kwargs.get("grammar_rules", ()))
            symbols = tuple(str(s) for s in kwargs.get("symbols", ()))
            specs.append(
                DocExampleSpec(
                    id=ex_id,
                    layer=str(kwargs["layer"]),
                    section=str(kwargs["section"]).strip(),
                    title=str(kwargs["title"]).strip(),
                    order=int(kwargs.get("order", 100)),
                    grammar_rules=grammar_rules,
                    symbols=symbols,
                    summary=str(kwargs.get("summary", "")).strip(),
                    file=rel_path,
                    test_name=node.name,
                    start_line=slice_start,
                    end_line=slice_end,
                    code=code_text,
                    sql=sql_text,
                )
            )

    specs.sort(key=lambda s: (s.layer, s.section, s.order, s.id))
    return specs


def build_manifest_dict(specs: Sequence[DocExampleSpec]) -> Dict[str, Any]:
    """Build deterministic JSON-serializable manifest indexed by id, layer, section, rule, symbol."""
    examples: Dict[str, Dict[str, Any]] = {}
    by_layer: Dict[str, List[str]] = {}
    by_section: Dict[str, List[str]] = {}
    by_grammar_rule: Dict[str, List[str]] = {}
    by_symbol: Dict[str, List[str]] = {}

    for spec in specs:
        examples[spec.id] = asdict(spec)
        by_layer.setdefault(spec.layer, []).append(spec.id)
        by_section.setdefault(spec.section, []).append(spec.id)
        for rule in spec.grammar_rules:
            by_grammar_rule.setdefault(rule, []).append(spec.id)
        for sym in spec.symbols:
            by_symbol.setdefault(sym, []).append(spec.id)

    return {
        "version": 1,
        "examples": examples,
        "by_layer": by_layer,
        "by_section": by_section,
        "by_grammar_rule": by_grammar_rule,
        "by_symbol": by_symbol,
    }


def write_manifest(
    tests_root: Path,
    output_path: Path,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Collect all @doc_example specs and write the JSON manifest atomically."""
    specs = collect_doc_examples(tests_root, project_root=project_root)
    manifest = build_manifest_dict(specs)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest
