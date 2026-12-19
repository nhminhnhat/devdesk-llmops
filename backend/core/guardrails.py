"""SQL safety (`sqlparse` + `LIMIT 1000` auto-cap) and Python AST static guardrails."""

import ast
import re

import sqlparse
from sqlparse import tokens as T
from sqlparse.sql import Function, Identifier, IdentifierList, Statement

from backend.models.chat import GuardrailReport, RouteName
from backend.models.contracts import PythonResponse, SQLResponse

WRITE_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)

FORBIDDEN_SQL_KEYWORDS: frozenset[str] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "TRUNCATE",
        "REPLACE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "GRANT",
        "REVOKE",
        "EXEC",
        "EXECUTE",
    }
)
ALLOWED_READ_STARTS: frozenset[str] = frozenset({"SELECT", "WITH", "EXPLAIN"})
AGGREGATE_FUNCTIONS: frozenset[str] = frozenset(
    {"COUNT", "SUM", "AVG", "MIN", "MAX", "TOTAL", "GROUP_CONCAT"}
)
BLOCKED_PYTHON_BUILTINS: frozenset[str] = frozenset({"eval", "exec", "__import__", "compile"})
BLOCKED_PYTHON_CALLS: frozenset[str] = frozenset({"os.system", "os.popen", "shutil.rmtree"})
BLOCKED_PYTHON_MODULES: frozenset[str] = frozenset({"subprocess"})
_CLAUSE_STOP_KEYWORDS: frozenset[str] = frozenset({"FROM", "WHERE", "ORDER BY", "LIMIT", "HAVING"})
_NON_SINGLE_ROW_KEYWORDS: frozenset[str] = frozenset(
    {"GROUP BY", "UNION", "UNION ALL", "INTERSECT", "EXCEPT"}
)


def strip_sql_comments(sql: str) -> str:
    """Remove `--` and `/* ... */` comments so hidden payloads cannot evade parsing."""
    return sqlparse.format(sql, strip_comments=True).strip()


def split_sql_statements(sql: str) -> list[Statement]:
    """Parse comment-stripped SQL into non-empty statements."""
    cleaned = strip_sql_comments(sql)
    if not cleaned:
        return []
    return [
        stmt
        for stmt in sqlparse.parse(cleaned)
        if str(stmt).strip() and str(stmt).strip() != ";"
    ]


def _first_keyword_upper(stmt: Statement) -> str:
    for tok in stmt.flatten():
        if not tok.is_whitespace and tok.ttype not in T.Comment:
            return tok.value.strip().upper()
    return ""


def find_forbidden_sql_keyword(sql: str) -> str | None:
    """Return the first forbidden write/DDL keyword token, ignoring strings and comments."""
    for stmt in split_sql_statements(sql):
        for tok in stmt.flatten():
            if tok.is_whitespace or tok.ttype in T.String or tok.ttype in T.Comment:
                continue
            word = tok.value.strip().upper()
            # Include T.Name because sqlparse tags SQLite PRAGMA as a Name token.
            is_code_token = tok.is_keyword or tok.ttype in T.Keyword or tok.ttype is T.Name
            if word in FORBIDDEN_SQL_KEYWORDS and is_code_token:
                return word
    return None


def has_top_level_limit(stmt: Statement) -> bool:
    """Return True only when the outer query itself has a LIMIT clause (ignoring CTEs)."""
    return any(tok.is_keyword and tok.normalized == "LIMIT" for tok in stmt.tokens)


def _is_aggregate_expr(token: object) -> bool:
    if isinstance(token, Function):
        return (token.get_name() or "").upper() in AGGREGATE_FUNCTIONS
    if isinstance(token, Identifier):
        first = token.token_first(skip_ws=True, skip_cm=True)
        return isinstance(first, Function) and (first.get_name() or "").upper() in (
            AGGREGATE_FUNCTIONS
        )
    return False


def is_pure_aggregate_query(stmt: Statement) -> bool:
    """Return True for single-row aggregates such as `SELECT COUNT(*) FROM users`."""
    for tok in stmt.tokens:
        if tok.is_keyword and tok.normalized in _NON_SINGLE_ROW_KEYWORDS:
            return False
    # Window functions (OVER) preserve input row count rather than collapsing to 1 row.
    if any(tok.is_keyword and tok.normalized == "OVER" for tok in stmt.flatten()):
        return False

    select_indices = [
        idx
        for idx, tok in enumerate(stmt.tokens)
        if tok.is_keyword and tok.normalized in {"SELECT", "SELECT DISTINCT"}
    ]
    if not select_indices:
        return False

    projection: list[object] = []
    for tok in stmt.tokens[select_indices[-1] + 1 :]:
        if tok.is_whitespace or str(tok).strip() == ";":
            continue
        if tok.is_keyword and tok.normalized in _CLAUSE_STOP_KEYWORDS:
            break
        if isinstance(tok, IdentifierList):
            projection.extend(tok.get_identifiers())
        else:
            projection.append(tok)
    return bool(projection) and all(_is_aggregate_expr(item) for item in projection)


def apply_sql_row_limit(
    sql: str,
    stmt: Statement,
    *,
    default_row_limit: int,
) -> tuple[str, bool]:
    """Append `LIMIT N` to unbounded read queries that can return many rows."""
    if default_row_limit <= 0:
        return sql, False
    if _first_keyword_upper(stmt) == "EXPLAIN":
        return sql, False
    if has_top_level_limit(stmt) or is_pure_aggregate_query(stmt):
        return sql, False
    base = sql.rstrip().rstrip(";").rstrip()
    return f"{base} LIMIT {default_row_limit}", True


def validate_sql_response(
    response: SQLResponse,
    *,
    default_row_limit: int = 1000,
) -> tuple[SQLResponse, GuardrailReport]:
    """Enforce read-only, single-statement SQL policy and auto-cap unbounded SELECT queries."""
    stmts = split_sql_statements(response.sql)
    if len(stmts) != 1:
        return response, GuardrailReport(
            passed=False,
            blocked_reason="Multi-statement SQL is not allowed.",
        )

    forbidden = find_forbidden_sql_keyword(response.sql)
    if forbidden is not None:
        return response, GuardrailReport(
            passed=False,
            blocked_reason=f"Forbidden write/DDL SQL keyword detected: {forbidden}.",
        )

    stmt = stmts[0]
    first_word = _first_keyword_upper(stmt)
    if first_word not in ALLOWED_READ_STARTS:
        return response, GuardrailReport(
            passed=False,
            blocked_reason=(
                f"Only read-only queries (SELECT/WITH/EXPLAIN) are allowed, got '{first_word}'."
            ),
        )

    rewritten_sql, was_rewritten = apply_sql_row_limit(
        response.sql,
        stmt,
        default_row_limit=default_row_limit,
    )
    if was_rewritten:
        updated = response.model_copy(update={"sql": rewritten_sql, "is_read_only": True})
        return updated, GuardrailReport(
            passed=True,
            warnings=[f"Auto-appended LIMIT {default_row_limit} for row-safety."],
            rewritten=True,
        )
    return response, GuardrailReport(passed=True)


def _collect_import_aliases(tree: ast.AST) -> tuple[dict[str, str], dict[str, str], str | None]:
    """Collect module and function aliases and flag blocked module imports."""
    module_aliases: dict[str, str] = {}
    symbol_aliases: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in BLOCKED_PYTHON_MODULES:
                    return module_aliases, symbol_aliases, f"Blocked module import: {alias.name}"
                module_aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            root = mod_name.split(".", 1)[0]
            if root in BLOCKED_PYTHON_MODULES:
                return module_aliases, symbol_aliases, f"Blocked module import: {mod_name}"
            for alias in node.names:
                full = f"{mod_name}.{alias.name}" if mod_name else alias.name
                symbol_aliases[alias.asname or alias.name] = full
    return module_aliases, symbol_aliases, None


def find_dangerous_python_pattern(code: str) -> str | None:
    """Inspect a Python AST statically for high-risk builtins, calls, or imports."""
    tree = ast.parse(code)
    module_aliases, symbol_aliases, import_error = _collect_import_aliases(tree)
    if import_error is not None:
        return import_error

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in BLOCKED_PYTHON_BUILTINS:
                return f"Blocked Python builtin call: {func.id}()"
            resolved = symbol_aliases.get(func.id, "")
            if resolved in BLOCKED_PYTHON_CALLS:
                return f"Blocked dangerous call: {resolved}()"
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            target_mod = module_aliases.get(func.value.id, func.value.id)
            resolved = f"{target_mod}.{func.attr}"
            if resolved in BLOCKED_PYTHON_CALLS:
                return f"Blocked dangerous call: {resolved}()"
    return None


def validate_python_response(response: PythonResponse) -> tuple[PythonResponse, GuardrailReport]:
    """Verify generated Python parses cleanly and avoids blocked dangerous AST patterns."""
    try:
        reason = find_dangerous_python_pattern(response.code)
    except SyntaxError as exc:
        return response, GuardrailReport(
            passed=False,
            blocked_reason=f"Invalid Python syntax: {exc.msg} (line {exc.lineno})",
        )
    if reason is not None:
        return response, GuardrailReport(passed=False, blocked_reason=reason)
    return response, GuardrailReport(passed=True)


def apply_guardrails(
    route: RouteName,
    payload: SQLResponse | PythonResponse,
    *,
    default_row_limit: int = 1000,
) -> tuple[SQLResponse | PythonResponse, GuardrailReport]:
    """Dispatch validated skill payloads to the matching SQL or Python safety guardrail."""
    if route == "sql_copilot" and isinstance(payload, SQLResponse):
        return validate_sql_response(payload, default_row_limit=default_row_limit)
    if route == "python_code" and isinstance(payload, PythonResponse):
        return validate_python_response(payload)
    raise ValueError(f"Mismatched route '{route}' and payload type '{type(payload).__name__}'.")
